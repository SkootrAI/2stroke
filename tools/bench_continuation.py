#!/usr/bin/env python3
"""Measure cold prefill, greedy generation and cached continuation on 2stroke.

  2stroke serve MODEL --served-model-name=bench --port=8080 --max-context=40960 --prefix-cache-headroom=8192
  python3 tools/bench_continuation.py --model bench
  python3 tools/bench_continuation.py --model bench --prefill 128 --generate 16 --append 32

The default run needs 38,913 context slots and a tokenizer with single-token
space-prefixed letters (e.g. Qwen3). The repetitive prompt favors speculation.
Rates are client-side estimates, including HTTP and server scheduling overhead.
"""
import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def complete(args, headers, prompt, count):
    body = dict(model=args.model, prompt=prompt, max_tokens=count, temperature=0,
                ignore_eos=True, stream=True, stream_options={"include_usage": True})
    request = urllib.request.Request(args.url.rstrip("/") + "/v1/completions",
                                     json.dumps(body).encode(), headers)
    if args.api_key_file:
        request.add_unredirected_header("Authorization", "Bearer " + args.api_key_file.read_text().strip())
    pieces = []
    usage = None
    first = None
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise ValueError(chunk["error"])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk["choices"]:
                if choice.get("text"):
                    if first is None:
                        first = time.perf_counter()
                    pieces.append(choice["text"])
        else:
            raise ValueError("incomplete SSE response")
    end = time.perf_counter()
    if not usage or usage.get("completion_tokens") != count:
        raise ValueError(f"expected {count} generated tokens, received {usage}")
    if first is None and count > 1:
        raise ValueError("empty generation cannot be reused as a text prefix")
    return "".join(pieces), usage, (first or end) - start, end - start


def check_usage(usage, prompt, cached):
    actual = usage.get("prompt_tokens"), usage.get("prompt_tokens_details", {}).get("cached_tokens")
    if actual[0] != prompt or actual[1] not in cached:
        raise ValueError(f"expected (prompt_tokens, cached_tokens) = {(prompt, cached)}, got {actual}. "
                         "Check text retokenization, prefix caching and --prefix-cache-headroom=8192.")


def benchmark(args):
    headers = {"Content-Type": "application/json", "X-2stroke-Tenant": uuid.uuid4().hex}
    prompt = (" A B C D" * ((args.prefill + 3) // 4))[:2 * args.prefill]
    text, cold, ttft, elapsed = complete(args, headers, prompt, args.generate)
    check_usage(cold, args.prefill, (0,))
    prefix = cold["prompt_tokens"] + cold["completion_tokens"]
    suffix = (" E F G H" * ((args.append + 3) // 4))[:2 * args.append]
    _, warm, _, duration = complete(args, headers, prompt + text + suffix, 1)
    # The last sampled token normally still needs feeding. A speculative round
    # can commit beyond the delivery limit, feeding the final delivered token too.
    check_usage(warm, prefix + args.append, (prefix - 1, prefix))
    uncached = warm["prompt_tokens"] - warm["prompt_tokens_details"]["cached_tokens"]
    return dict(model=args.model, cold_usage=cold, continuation_usage=warm,
                ttft_s=ttft, cold_prefill_tps=args.prefill / ttft,
                decode_s=elapsed - ttft, decode_tps=(args.generate - 1) / (elapsed - ttft),
                appended_tokens=args.append, uncached_tokens=uncached,
                continuation_s=duration, continuation_prefill_tps=uncached / duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--prefill", type=int, default=32768)
    parser.add_argument("--generate", type=int, default=2048)
    parser.add_argument("--append", type=int, default=4096)
    args = parser.parse_args()
    if min(args.prefill, args.append) < 1 or args.generate < 2:
        parser.error("prefill and append must be positive, generate must be at least 2")
    try:
        print(json.dumps(benchmark(args), indent=2))
    except urllib.error.HTTPError as exc:
        parser.exit(1, f"{exc} {exc.read(512).decode(errors='replace')}\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
