#!/usr/bin/env python3
"""Pre-release and agent-harness smoke check for any 2stroke served model.

Verifies both non-streaming and SSE streaming OpenAI `/v1/chat/completions` paths:
  1. Plain chat completion (non-streaming, no leaked chat-template tokens)
  2. Reasoning mode (non-streaming, no leaked <think>/<thought> tags in content)
  3. Streaming SSE chat (delta.content chunks, valid finish_reason, [DONE], no leaks)
  4. Streaming SSE tool call with reasoning (delta.tool_calls reassembly, valid JSON args, no leaks)
  5. Streaming SSE multi-line / code tool argument (HTML + quotes + newlines + '&' escaping)
  6. Constrained tool_choice="required" (forces valid tool call even with reasoning off)
  7. Streaming SSE multi-turn tool round-trip (assistant tool_call -> role="tool" -> final answer)
  8. Multi-chunk prefill (~4K+ tokens) completes cleanly with coherent output

Usage:
  python3 tools/model_smoke_check.py --url http://127.0.0.1:8080 --model <name> [--api-key-file PATH] [--skip-long]
"""
import argparse
import json
import re
import sys
import time
import urllib.request

LEAK_PATTERNS = [
    r"<tool_call>",
    r"</tool_call>",
    r"<function=",
    r"<function\s+name=",
    r"</function>",
    r"<parameter=",
    r"<param\s+name=",
    r"</param>",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    r"<think>",
    r"</think>",
]

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]

WRITE_FILE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 text content to a file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    }
]


def post_chat(base_url: str, api_key: str, payload: dict, timeout: int = 120) -> tuple[dict, float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.monotonic() - t0


def post_chat_stream(base_url: str, api_key: str, payload: dict, timeout: int = 120) -> tuple[dict, float]:
    """Send a stream=true request and reassemble OpenAI SSE chunks into a chat message dict."""
    body = dict(payload)
    body["stream"] = True
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict] = {}
    finish_reason = None
    saw_done = False
    chunk_count = 0

    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data_str)
            chunk_count += 1
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for tc_delta in delta.get("tool_calls") or []:
                idx = tc_delta.get("index", 0)
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc_delta.get("id"):
                    entry["id"] = tc_delta["id"]
                if tc_delta.get("type"):
                    entry["type"] = tc_delta["type"]
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]

    dt = time.monotonic() - t0
    assert saw_done, "SSE stream ended without data: [DONE]"
    assert chunk_count > 0, "SSE stream produced 0 data chunks"

    tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    msg: dict = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "message": msg,
        "finish_reason": finish_reason,
        "chunks": chunk_count,
    }, dt


def check_no_leaks(text: str, label: str) -> None:
    if not text:
        return
    for pat in LEAK_PATTERNS:
        if re.search(pat, text):
            raise AssertionError(f"{label}: leaked template/tool tag {pat!r} in content: {text[:240]!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--model", required=True, help="Served model name")
    ap.add_argument("--api-key", default="", help="Optional bearer token")
    ap.add_argument("--api-key-file", default="", help="Optional file containing bearer token")
    ap.add_argument("--skip-long", action="store_true", help="Skip 4K prefill check")
    args = ap.parse_args()

    api_key = args.api_key
    if not api_key and args.api_key_file:
        api_key = open(args.api_key_file).read().strip()

    failures = []

    def run_check(name: str, fn):
        try:
            detail = fn()
            print(f"[PASS] {name}: {detail}", flush=True)
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}", flush=True)
            failures.append((name, str(exc)))

    # 1. Plain chat (non-streaming)
    def check_plain():
        data, dt = post_chat(args.url, api_key, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Reply with exactly the word OK."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        })
        ch = data["choices"][0]
        content = ch["message"].get("content") or ""
        check_no_leaks(content, "plain")
        assert content.strip(), "empty content"
        return f"finish={ch.get('finish_reason')} {dt:.2f}s content={content.strip()[:40]!r}"

    # 2. Reasoning mode (non-streaming)
    def check_reasoning():
        data, dt = post_chat(args.url, api_key, {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply concisely."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning": {"effort": "medium"},
        })
        ch = data["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        check_no_leaks(content, "reasoning")
        assert "391" in content or "391" in rc, f"expected 391 in answer/reasoning, got {content[:120]!r}"
        return f"finish={ch.get('finish_reason')} {dt:.2f}s rc_len={len(rc)} content={content.strip()[:50]!r}"

    # 3. Streaming SSE plain chat
    def check_stream_plain():
        res, dt = post_chat_stream(args.url, api_key, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
            "max_tokens": 48,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        })
        content = res["message"].get("content") or ""
        check_no_leaks(content, "stream_plain")
        assert res["finish_reason"] == "stop", f"expected stop, got {res['finish_reason']!r}"
        assert "1" in content and "5" in content, f"unexpected streamed text: {content[:80]!r}"
        return f"chunks={res['chunks']} {dt:.2f}s content={content.strip()[:40]!r}"

    # 4. Streaming SSE tool call (with reasoning enabled, matching agentic harnesses)
    saved_stream_tc = {}

    def check_stream_tool_call():
        res, dt = post_chat_stream(args.url, api_key, {
            "model": args.model,
            "messages": [
                {"role": "system", "content": "You have tools available. Always use get_weather when asked for weather."},
                {"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."},
            ],
            "tools": WEATHER_TOOLS,
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning": {"effort": "medium"},
        })
        msg = res["message"]
        check_no_leaks(msg.get("content") or "", "stream_tool_call")
        assert res["finish_reason"] == "tool_calls", f"expected finish_reason=tool_calls, got {res['finish_reason']!r} (content={msg.get('content','')[:100]!r})"
        tcs = msg.get("tool_calls") or []
        assert len(tcs) >= 1, "no streamed tool_calls returned"
        tc = tcs[0]
        assert tc.get("id"), "streamed tool_call missing id"
        fn = tc.get("function") or {}
        assert fn.get("name") == "get_weather", f"unexpected tool name {fn.get('name')!r}"
        parsed = json.loads(fn.get("arguments") or "{}")
        assert "city" in parsed, f"missing 'city' arg in {parsed}"
        saved_stream_tc["msg"] = {
            "role": "assistant",
            "content": msg.get("content") or None,
            "tool_calls": tcs,
        }
        saved_stream_tc["tc"] = tc
        rc_len = len(msg.get("reasoning_content") or "")
        return f"chunks={res['chunks']} rc_len={rc_len} {dt:.2f}s name={fn['name']} args={parsed}"

    # 5. Streaming SSE multi-turn tool round-trip
    def check_stream_tool_roundtrip():
        assert "tc" in saved_stream_tc, "skipped because stream_tool_call failed"
        tc = saved_stream_tc["tc"]
        res, dt = post_chat_stream(args.url, api_key, {
            "model": args.model,
            "messages": [
                {"role": "system", "content": "You have tools available. Always use get_weather when asked for weather."},
                {"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."},
                saved_stream_tc["msg"],
                {"role": "tool", "tool_call_id": tc["id"], "content": '{"temp_c": 22, "condition": "sunny"}'},
            ],
            "tools": WEATHER_TOOLS,
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        })
        content = res["message"].get("content") or ""
        check_no_leaks(content, "stream_tool_roundtrip")
        assert res["finish_reason"] == "stop", f"expected stop, got {res['finish_reason']!r}"
        assert "22" in content or "sunny" in content.lower(), f"expected tool result reflected, got {content[:120]!r}"
        return f"chunks={res['chunks']} {dt:.2f}s content={content.strip()[:60]!r}"

    # 6. Streaming SSE multi-line / code-bearing tool argument (catches XML/CDATA & JSON escaping bugs)
    def check_stream_multiline_tool_arg():
        res, dt = post_chat_stream(args.url, api_key, {
            "model": args.model,
            "messages": [
                {"role": "user", "content": 'Call write_file with path="index.html" and content set to a 2-line HTML snippet containing <h1>Hello & Welcome</h1> and a quoted attribute class="hero".'},
            ],
            "tools": WRITE_FILE_TOOLS,
            "tool_choice": "required",
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        })
        msg = res["message"]
        check_no_leaks(msg.get("content") or "", "stream_multiline_tool_arg")
        assert res["finish_reason"] == "tool_calls", f"expected finish_reason=tool_calls, got {res['finish_reason']!r}"
        tcs = msg.get("tool_calls") or []
        assert len(tcs) >= 1, "no tool_calls returned"
        fn = tcs[0].get("function") or {}
        assert fn.get("name") == "write_file", f"unexpected tool name {fn.get('name')!r}"
        parsed = json.loads(fn.get("arguments") or "{}")
        assert parsed.get("path"), f"missing path in {parsed}"
        body = parsed.get("content") or ""
        assert "<h1" in body and "&" in body and "hero" in body, f"unexpected HTML content: {body[:120]!r}"
        return f"chunks={res['chunks']} {dt:.2f}s path={parsed['path']!r} content_len={len(body)}"

    # 7. Constrained tool_choice="required" (non-streaming, reasoning off)
    def check_tool_choice_required():
        data, dt = post_chat(args.url, api_key, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Check the weather in Paris."}],
            "tools": WEATHER_TOOLS,
            "tool_choice": "required",
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        })
        ch = data["choices"][0]
        msg = ch["message"]
        check_no_leaks(msg.get("content") or "", "tool_choice_required")
        assert ch.get("finish_reason") == "tool_calls", f"expected tool_calls, got {ch.get('finish_reason')!r}"
        tcs = msg.get("tool_calls") or []
        assert len(tcs) >= 1, "no tool_calls returned"
        fn = tcs[0].get("function") or {}
        assert fn.get("name") == "get_weather", f"unexpected tool name {fn.get('name')!r}"
        parsed = json.loads(fn.get("arguments") or "{}")
        assert "city" in parsed, f"missing 'city' arg in {parsed}"
        return f"{dt:.2f}s name={fn['name']} args={parsed}"

    # 8. Multi-chunk 4K+ prefill
    def check_long_prefill():
        blob = "".join(f"Log {i:04d}: subsystem=scheduler latency_ms={(i*17)%100} status=ok\n" for i in range(320))
        data, dt = post_chat(args.url, api_key, {
            "model": args.model,
            "messages": [{"role": "user", "content": blob + "\nReply with exactly the word DONE."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        })
        ch = data["choices"][0]
        content = ch["message"].get("content") or ""
        check_no_leaks(content, "long_prefill")
        pt = (data.get("usage") or {}).get("prompt_tokens", 0)
        assert pt >= 3000, f"expected >= 3000 prompt tokens, got {pt}"
        assert content.strip(), "empty content on 4K prefill"
        return f"prompt_tokens={pt} {dt:.2f}s ({pt/max(dt,1e-6):.0f} tok/s) content={content.strip()[:30]!r}"

    run_check("plain_chat", check_plain)
    run_check("reasoning", check_reasoning)
    run_check("stream_plain", check_stream_plain)
    run_check("stream_tool_call", check_stream_tool_call)
    run_check("stream_tool_roundtrip", check_stream_tool_roundtrip)
    run_check("stream_multiline_tool_arg", check_stream_multiline_tool_arg)
    run_check("tool_choice_required", check_tool_choice_required)
    if not args.skip_long:
        run_check("long_prefill_4k", check_long_prefill)

    if failures:
        print(f"\nFAILED {len(failures)} check(s).", file=sys.stderr)
        return 1
    print("\nALL MODEL SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
