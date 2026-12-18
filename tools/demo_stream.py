"""Terminal demo: stream a coding answer from the local Qwen4 server, then print the speed."""
import json, sys, time, urllib.request
prompt = "Write a Python function merge_intervals(intervals) that merges overlapping intervals, with a short docstring and two pytest tests."
sys.stdout.write("\x1b[1;32m$\x1b[0m qwen4 \"" + prompt + "\"\n\n"); sys.stdout.flush(); time.sleep(0.6)
body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": 1200, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request("http://127.0.0.1:" + __import__("os").environ.get("PORT", "11435") + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
t0 = time.time(); first = last = None; usage = None
with urllib.request.urlopen(req, timeout=300) as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]": continue
        d = json.loads(line[5:])
        if d.get("usage"): usage = d["usage"]
        for c in d.get("choices", []):
            t = (c.get("delta") or {}).get("content") or ""
            if t:
                now = time.time(); first = first or now; last = now
                sys.stdout.write(t); sys.stdout.flush()
n = usage["completion_tokens"]
sys.stdout.write(f"\n\n\x1b[1;36m{n} tokens in {last - first:.1f} s = {n / (last - first):.0f} tok/s\x1b[0m"
                 f"  first token {first - t0:.2f} s | Qwen4-35B-A3B 6-bit | M3 Max, offline\n")
sys.stdout.flush(); time.sleep(4)
