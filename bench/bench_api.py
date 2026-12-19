"""Decode speed of an OpenAI-compatible server on the same prompts as split2.sh.

usage: python3 -I bench_api.py <base_url> <model> [rounds]   (BENCH_API_KEY: optional bearer token)
Streams each answer and times from the first to the last generated token (reasoning included), so prefill is excluded.
"""
import json
import os
import sys
import time
import urllib.request

BASE, MODEL = sys.argv[1], sys.argv[2]
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1

PROMPTS = [
    ("code", "Write a complete Python module implementing an LRU cache class with O(1) get/put, docstrings and 8 assert tests. Only code.", 600),
    ("prose", "Explain in 4 short paragraphs how a hash map handles collisions and resizing.", 600),
]


def run(prompt, max_tokens):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if os.environ.get("BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t_first = t_last = None
    n_chunks = 0
    usage = None
    text = []
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta") or {}
                # Reasoning tokens (Muse Glimmer reasons briefly even with thinking off) are part of
                # completion_tokens, so the clock starts at the first token of either kind.
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                piece = delta.get("content")
                if piece or reasoning:
                    now = time.time()
                    t_first = t_first or now
                    t_last = now
                    n_chunks += 1
                if piece:
                    text.append(piece)
    n_tok = usage["completion_tokens"] if usage else n_chunks
    dt = (t_last - t_first) if t_first and t_last and t_last > t_first else float("nan")
    # the first token arrives at t_first, so n_tok - 1 tokens are decoded in dt
    return n_tok, (n_tok - 1) / dt, "".join(text)


run("hi", 8)
for r in range(ROUNDS):
    out = []
    for name, prompt, mt in PROMPTS:
        n, tps, _ = run(prompt, mt)
        out.append(f"{name}: {n} tok {tps:.1f} tok/s")
    print(f"round {r + 1}: " + " | ".join(out), flush=True)
