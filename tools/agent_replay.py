"""Turn a timed Claude Code stream-json log into an asciicast, for the README's agent demo.

Record (each event stamped with its arrival time):
    claude-qwen -p "<task>" --output-format stream-json --verbose < /dev/null \
        | python3 -I tools/agent_replay.py stamp events.jsonl
Render:
    python3 -I tools/agent_replay.py cast events.jsonl agent.cast "<task>"
    termtosvg render agent.cast bench/agent-demo.svg -t window_frame

Tool calls, tool results and the final line appear at the times they arrived. A text block is
typed out at ~110 tokens/s (~440 characters/s, this repo's decode speed) so that it finishes at
its real arrival time; thinking shows as one line with its real duration.
"""
import json
import os
import sys
import textwrap
import time

WIDTH, HEIGHT = 100, 38
CHARS_PER_S = 440.0
DIM, BOLD, GREEN, CYAN, RESET = "\x1b[2m", "\x1b[1m", "\x1b[32m", "\x1b[36m", "\x1b[0m"


def stamp(out_path):
    t0 = time.time()
    with open(out_path, "w") as out:
        for line in sys.stdin:
            line = line.strip()
            if line:
                out.write(json.dumps({"t": round(time.time() - t0, 3), "ev": json.loads(line)}) + "\n")
                out.flush()


def clock(t):
    return f"{DIM}{int(t // 60)}:{t % 60:04.1f}{RESET}"


def cast(events_path, cast_path, task):
    rows = [json.loads(l) for l in open(events_path)]
    cwd = next((r["ev"].get("cwd") for r in rows if r["ev"].get("cwd")), None) or ""
    rel = lambda s: s.replace(cwd + "/", "").replace(cwd, ".") if cwd else s
    out = []  # [time, text]

    def emit(t, text):
        out.append([round(max(t, out[-1][0] if out else 0.0), 3), text.replace("\n", "\r\n")])

    def line_with_clock(t, text, visible_len):
        pad = max(1, WIDTH - 7 - visible_len)
        emit(t, text + " " * pad + clock(t) + "\n")

    prompt = textwrap.wrap(f'claude-qwen -p "{task}"', WIDTH - 4)
    emit(0.0, f"{BOLD}{GREEN}${RESET} " + ("\n  ".join(prompt)) + "\n\n")
    last_t = 0.0
    think_start = None
    for r in rows:
        t, ev = r["t"], r["ev"]
        if ev.get("type") == "user":
            for c in ev["message"].get("content", []):
                if not (isinstance(c, dict) and c.get("type") == "tool_result"):
                    continue
                body = c.get("content")
                body = body if isinstance(body, str) else " ".join(x.get("text", "") for x in body if isinstance(x, dict))
                lines = [rel(l) for l in body.strip().splitlines() if l.strip()]
                if last_tool.startswith("ls"):
                    emit(t, f"  {DIM}⎿  {'  '.join(lines)[:WIDTH - 6]}{RESET}\n")
                elif "pytest" in last_tool and lines:
                    emit(t, f"  {DIM}⎿  {lines[-1][:WIDTH - 6]}{RESET}\n")
            think_start = t
            last_t = t
        elif ev.get("type") == "assistant":
            for c in ev["message"].get("content", []):
                kind = c.get("type")
                if kind == "thinking":
                    if len(c.get("thinking", "")) > 20 and think_start is not None:
                        msg = f"✻ Thought for {t - think_start:.1f}s"
                        emit(think_start, f"{DIM}✻ Thinking…{RESET}")
                        emit(t, f"\r\x1b[K{DIM}{msg}{RESET}\n")
                    last_t = t
                elif kind == "text":
                    text = c["text"].strip().replace("**", "").replace("`", "")  # Claude Code renders these
                    wrapped = "\n".join("\n".join(textwrap.wrap(p, WIDTH - 2)) if p else "" for p in text.split("\n"))
                    start = max(last_t, t - len(wrapped) / CHARS_PER_S)
                    step = (t - start) / max(1, len(wrapped) // 8)
                    for i in range(0, len(wrapped), 8):
                        emit(start + (i // 8) * step, wrapped[i:i + 8])
                    emit(t, "\n\n")
                    last_t = t
                elif kind == "tool_use":
                    name, inp = c["name"], c.get("input", {})
                    if name in ("Read", "Edit", "Write"):
                        arg = os.path.basename(inp.get("file_path", ""))
                    elif name == "Bash":
                        arg = rel(inp.get("command", "")).split(" && cd ")[0]
                    else:
                        arg = ""
                    last_tool = arg if name == "Bash" else name
                    label = f"● {name}({arg})"
                    line_with_clock(t, f"{CYAN}●{RESET} {BOLD}{name}{RESET}({arg})", len(label))
                    last_t = t
        elif ev.get("type") == "result":
            turns = ev.get("num_turns")
            emit(t, f"{GREEN}✓{RESET} done in {t:.1f}s, {turns} turns, Qwen4-35B-A3B on this Mac (oMLX, 127.0.0.1:11435)\n")
            end = t
    out.append([round(end + 4.0, 3), ""])
    with open(cast_path, "w") as f:
        f.write(json.dumps({"version": 2, "width": WIDTH, "height": HEIGHT, "env": {"TERM": "xterm-256color"}}) + "\n")
        for t, text in out:
            f.write(json.dumps([t, "o", text]) + "\n")
    print(f"{len(out)} frames, {out[-1][0]:.1f}s")


last_tool = ""
if __name__ == "__main__":
    if sys.argv[1] == "stamp":
        stamp(sys.argv[2])
    else:
        cast(sys.argv[2], sys.argv[3], sys.argv[4])
