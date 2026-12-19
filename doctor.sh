#!/bin/bash
# mac-agent-turbo doctor: checks the installed stack and prints a report to paste into an issue.
#   ./doctor.sh            (same PREFIX / PORT variables as install.sh)
set -uo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "${PREFIX:-}" ]]; then
  if [[ -d "$HOME/qwen4-mac-turbo" ]]; then PREFIX="$HOME/qwen4-mac-turbo"; else PREFIX="$HOME/mac-agent-turbo"; fi
fi
if [[ -z "${LABEL:-}" ]]; then
  if [[ -f "$HOME/Library/LaunchAgents/com.qwen4-mac-turbo.omlx.plist" ]]; then LABEL="com.qwen4-mac-turbo.omlx"; else LABEL="com.mac-agent-turbo.omlx"; fi
fi
PORT="${PORT:-11435}"
OMLX="${OMLX:-$PREFIX/omlx}"
PY="$OMLX/.venv/bin/python"
BASE="http://127.0.0.1:$PORT"
ok() { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }
bad() { printf '  [FAIL] %s\n' "$*"; }

echo "mac-agent-turbo doctor ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown))"

echo "Mac"
echo "  $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}'); (( free_gb >= 40 )) && ok "$free_gb GB free" || warn "only $free_gb GB free"

echo "oMLX ($OMLX)"
if [[ -d "$OMLX/.git" ]]; then
  ok "commit $(git -C "$OMLX" rev-parse --short HEAD), pinned $(grep -o '^OMLX_REF="[0-9a-f]\{7\}' "$REPO/install.sh" | cut -d'"' -f2)"
  for p in "$REPO"/patches/omlx-*.patch; do
    n=$(basename "$p")
    if git -C "$OMLX" apply --reverse --check "$p" 2>/dev/null; then ok "patch applied: $n"
    elif git -C "$OMLX" apply --check "$p" 2>/dev/null; then warn "patch not applied: $n"
    else bad "patch does not apply: $n"; fi
  done
else
  bad "no oMLX checkout at $OMLX (set PREFIX or OMLX)"
fi

echo "MLX"
if [[ -x "$PY" ]]; then
  ver=$("$PY" -c "import mlx.core as mx; print(mx.__version__)" 2>/dev/null) && ok "mlx $ver" || bad "mlx does not import"
  "$PY" -c "import mlx.core as mx; a = mx.ones((64, 64)); mx.eval(a @ a); mx.synchronize()" 2>/dev/null \
    && ok "mlx runs on the GPU" || bad "mlx fails on the GPU (shared-event bug? re-run install.sh)"
  "$PY" -c "from omlx.custom_kernels import native_kernel_status as s; import sys; bad = [k for k, v in s().items() if not v['available']]; print(bad); sys.exit(1 if bad else 0)" >/dev/null 2>&1 \
    && ok "native oMLX kernels available" || warn "some native oMLX kernels missing (full Xcode needed for the fast paths)"
else
  bad "no venv python at $PY"
fi
tmpd=$(mktemp -d)
if clang -fobjc-arc -framework Metal -framework Foundation -o "$tmpd/probe" "$REPO/tools/metal/shared_event_limit.m" 2>/dev/null; then
  if "$tmpd/probe" 2 0 | grep -q "held 2/2"; then ok "macOS shared events normal"
  else warn "macOS allows only one live MTLSharedEvent (beta bug); the patched MLX is required (see the 'mlx runs on the GPU' line)"; fi
fi
rm -rf "$tmpd"

echo "Server ($BASE)"
if health=$(curl -sf -m 5 "$BASE/health"); then
  ok "healthy, default model $(echo "$health" | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("default_model"))' 2>/dev/null)"
  models=$(curl -sf -m 5 "$BASE/v1/models" | "$PY" -c 'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin)["data"]))' 2>/dev/null)
  [[ "$models" == *qwen4* ]] && ok "models: $models" || warn "no qwen4 alias (models: $models)"
  t0=$("$PY" -c 'import time; print(time.time())')
  out=$(curl -sf -m 300 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model": "qwen4",
    "messages": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, with a docstring."}],
    "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}')
  if [[ -n "$out" ]]; then
    "$PY" -c "import json, sys; u = json.loads(sys.argv[1])['usage']; print(f\"  [ok]   {u['completion_tokens']} tokens, {u.get('generation_tokens_per_second', 0):.0f} tok/s decode\")" "$out"
  else bad "chat request failed"; fi
else
  bad "no server on $BASE (launchctl print gui/$(id -u)/$LABEL, or check the log)"
fi

echo "Launchers"
[[ -x "$HOME/.local/bin/claude-qwen" ]] && ok "claude-qwen" || warn "claude-qwen not in ~/.local/bin"
command -v claude >/dev/null && ok "claude $(claude --version 2>/dev/null | head -1)" || warn "Claude Code not installed"
[[ -f "$HOME/.codex/qwen.config.toml" ]] && ok "codex profile qwen" || warn "no ~/.codex/qwen.config.toml"
[[ -f "$HOME/.config/goose/custom_providers/omlx_qwen4.json" ]] && ok "goose provider" || warn "no goose provider"
