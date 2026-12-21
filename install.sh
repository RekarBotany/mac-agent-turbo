#!/bin/bash
# mac-agent-turbo installer: Qwen4-35B-A3B (abliterated) on an Apple Silicon Mac through a patched oMLX,
# with the 6-bit build as the default model, a launchd service, and launchers for Claude Code, Codex and Goose.
#
#   ./install.sh                         # everything, defaults below
#   VARIANTS=q6,fast,q8 ./install.sh     # also build the 4/6/8 mix and serve the 8-bit source
#   VARIANTS=q4 ./install.sh             # 4-bit only (the default on 32-47 GB Macs)
#   VARIANTS=q6,glimmer ./install.sh     # also Meta's Muse Glimmer 1.5 30B, official 4-bit (alias glimmer, launcher claude-glimmer)
#   VARIANTS=glimmer-uncensored ./install.sh   # Glimmer with its refusal direction removed (alias/launcher glimmer-uncensored)
#   VARIANTS=q6,nano-uncensored ./install.sh   # also Mistral 5 Nano 95B-A7B, abliterated, 4-bit (56 GB; 96 GB+ Macs)
#   MODEL_SRC=/path/to/oQ8e ./install.sh # reuse an already downloaded 8-bit checkpoint
#
# Re-running is safe: finished steps are skipped.
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
# oMLX source, venv and build files. Installs made before the rename to mac-agent-turbo keep ~/qwen4-mac-turbo.
if [[ -z "${PREFIX:-}" ]]; then
  if [[ -d "$HOME/qwen4-mac-turbo" ]]; then PREFIX="$HOME/qwen4-mac-turbo"; else PREFIX="$HOME/mac-agent-turbo"; fi
fi
MODELS="${MODELS:-$HOME/models/mlx}"             # directory the server serves models from
PORT="${PORT:-11435}"
API_KEY="${API_KEY:-local-qwen}"                 # admin key; inference on 127.0.0.1 needs none
VARIANTS="${VARIANTS:-}"                         # q6, fast, q4, q8 (Qwen4 builds), glimmer, glimmer-uncensored (Muse Glimmer 1.5), nano-uncensored; default by memory
MODEL_SRC="${MODEL_SRC:-}"
NO_LAUNCHD="${NO_LAUNCHD:-0}"                    # 1: run the server in the background instead of a launchd job
if [[ -z "${LABEL:-}" ]]; then                     # launchd label; earlier installs keep the old one
  if [[ -f "$HOME/Library/LaunchAgents/com.qwen4-mac-turbo.omlx.plist" ]]; then LABEL="com.qwen4-mac-turbo.omlx"; else LABEL="com.mac-agent-turbo.omlx"; fi
fi
DRAFTER="${DRAFTER:-dflash2}"                    # dflash2 (0.79 GB block drafter, faster) or mtp (the model's own head)

OMLX_GIT="https://github.com/jundot/omlx.git"
OMLX_REF="70b48f6a02321430db2276d0fd7d0454724db2a0"   # v0.8.7, the release these patches were measured on (Mistral 5 Nano needs 0.8.6+)
HF_REPO="mlx-community/Huihui-Qwen4-35B-A3B-abliterated-oQ8e-mtp"
SRC_NAME="Huihui-Qwen4-35B-A3B-abliterated-oQ8e-mtp"
Q6_NAME="Huihui-Qwen4-35B-A3B-abliterated-oQ6w-mtp"
FAST_NAME="Huihui-Qwen4-35B-A3B-abliterated-oQ6e4d6-mtp"
Q4_NAME="Huihui-Qwen4-35B-A3B-abliterated-oQ4w-mtp"
# Activation importance of the 8-bit model on oMLX's calibration set; collecting it needs ~40 GB and ~20 min.
IMATRIX_URL="https://github.com/RekarBotany/mac-agent-turbo/releases/download/v1.1.0/imatrix8.npz"
IMATRIX_SHA256="71cf0cb64bb15440121221945f4ea91c3364d836cb780dad99e3c94437ed15c5"
# DFlash2 block drafter for Qwen4-35B-A3B (Apache-2.0), pinned to the revision measured in the README.
DRAFTER_REPO="incoai/Qwen4-35B-A3B-DFlash2"
DRAFTER_REV="c5a9152602aa9af9165e518f1df3aa09688217fe"
# Meta's Muse Glimmer 1.5 (dense 30B, Apache-2.0): Meta's quantization-aware-trained INT4 checkpoint, converted to MLX
# without requantizing (tools/glimmer_int4_to_mlx.py), and Meta's INT4 DFlash-2 drafter, repacked the same way
# (tools/glimmer_drafter_int4_to_mlx.py). Pinned to the measured revisions.
GLIMMER_REPO="meta-models/Muse-Glimmer-1.5-30B-INT4"
GLIMMER_REV="a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
GLIMMER_NAME="Muse-Glimmer-1.5-30B-QAT4"
GLIMMER_UNC_NAME="Muse-Glimmer-1.5-30B-QAT4-uncensored"
GLIMMER_DRAFTER_REPO="meta-models/Muse-Glimmer-1.5-30B-INT4-assistant"
GLIMMER_DRAFTER_REV="1966a87abdb368b106ae19d1382667ecf6d0b928"
# Mistral 5 Nano (95B MoE, ~7B active; Mistral 5 Ecosystem licence: a separate commercial licence is needed above
# $1B revenue or for model-as-a-service), abliterated by kitaniai, oQ4e quant with its MTP head by KeyAI-LLM.
NANO_REPO="KeyAI-LLM/NemoChonk-Nano-95B-A7B-Abliterated-oQ4e-mtp"
NANO_REV="e60b91d986848e19589ea0a0f2052a61561f3f58"
NANO_NAME="NemoChonk-Nano-95B-A7B-Abliterated-oQ4e-mtp"

OMLX="$PREFIX/omlx"
PY="$OMLX/.venv/bin/python"
BASE="http://127.0.0.1:$PORT"
DRAFTER_DIR="$PREFIX/drafters/Qwen4-35B-A3B-DFlash2"   # outside $MODELS so it is not listed as a model
GLIMMER_DRAFTER_DIR="$PREFIX/drafters/Muse-Glimmer-1.5-30B-INT4-assistant-MLX"

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
has_variant() { [[ ",$VARIANTS," == *",$1,"* ]]; }
has_qwen() { has_variant q6 || has_variant fast || has_variant q4 || has_variant q8; }
# Glimmer launchers keep Qwen4 loaded for subagents and background requests when both fit comfortably
glimmer_split() { has_qwen && { has_variant glimmer || has_variant glimmer-uncensored; } && (( ${MEM_GB:-$(( $(sysctl -n hw.memsize) / 1073741824 ))} >= 96 )); }
has_glimmer() { has_variant glimmer || has_variant glimmer-uncensored; }
# Nano (57 GB resident) plus Qwen4 (29 GB) fit under the aggressive memory ceiling only on 128 GB Macs
nano_split() { has_qwen && has_variant nano-uncensored && (( ${MEM_GB:-$(( $(sysctl -n hw.memsize) / 1073741824 ))} >= 128 )); }

check_system() {
  say "Checking the Mac"
  [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || die "needs an Apple Silicon Mac"
  MEM_GB="${MEM_GB:-$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))}"
  local mem_gb=$MEM_GB
  (( mem_gb >= 32 )) || die "needs at least 32 GB of memory (this Mac has $mem_gb GB)"
  if [[ -z "$VARIANTS" ]]; then
    if (( mem_gb >= 64 )); then VARIANTS=q6; elif (( mem_gb >= 48 )); then VARIANTS=fast; else VARIANTS=q4; fi
  fi
  if (( mem_gb < 64 )); then
    ! has_variant q8 || die "the 8-bit model needs a 64 GB Mac"
    if (( mem_gb < 48 )) && { has_variant q6 || has_variant fast; }; then die "on a $mem_gb GB Mac use VARIANTS=q4"; fi
    ! has_variant q6 || echo "warning: the 6-bit model needs ~31 GB of GPU memory; fast or q4 fit a $mem_gb GB Mac better"
  fi
  if has_variant nano-uncensored && (( mem_gb < 96 )); then die "Mistral 5 Nano needs ~60 GB of GPU memory; this Mac has $mem_gb GB"; fi
  echo "variants: $VARIANTS"
  command -v git >/dev/null || die "git is missing (xcode-select --install)"
  PYTHON313="$(command -v python3.13 || true)"
  [[ -n "$PYTHON313" ]] || PYTHON313="$(brew --prefix python@3.13 2>/dev/null)/bin/python3.13"
  [[ -x "$PYTHON313" ]] || die "python3.13 is missing (brew install python@3.13)"
  local free_gb; free_gb=$(df -g "$HOME" | awk 'NR==2 {print $4}')
  (( free_gb >= 120 )) || echo "warning: only $free_gb GB free; the 8-bit download plus a 6-bit build needs ~100 GB"
  echo "$(sysctl -n machdep.cpu.brand_string), $mem_gb GB, macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
}

install_omlx() {
  say "Installing oMLX at $OMLX_REF"
  mkdir -p "$PREFIX"
  [[ -d "$OMLX/.git" ]] || git clone --quiet "$OMLX_GIT" "$OMLX"
  git -C "$OMLX" fetch --quiet origin "$OMLX_REF" 2>/dev/null || true
  if [[ "$(git -C "$OMLX" rev-parse HEAD)" != "$OMLX_REF" ]]; then
    git -C "$OMLX" diff --quiet || unpatch_omlx
    git -C "$OMLX" diff --quiet || die "$OMLX has local changes and is not at $OMLX_REF; move it away or set PREFIX"
    git -C "$OMLX" checkout --quiet "$OMLX_REF"
  fi
  [[ -x "$PY" ]] || "$PYTHON313" -m venv "$OMLX/.venv"
  if ! "$PY" -c "import omlx" 2>/dev/null; then
    "$PY" -m pip install --quiet --upgrade pip
    if xcrun -sdk macosx metal -v >/dev/null 2>&1; then
      make -C "$OMLX" install PYTHON="$PY"
    else
      echo "warning: no Metal compiler (install full Xcode for the fast kernels); installing without them"
      make -C "$OMLX" install-no-kernels PYTHON="$PY"
    fi
  fi
}

OMLX_PATCHES=(omlx-skip-namespace-tools omlx-mtp-draft-vocab omlx-anthropic-cache-friendly omlx-reply-tail
  omlx-anthropic-thinking-opt-in omlx-glimmer-tool-names omlx-glimmer-verify-speed omlx-m3max-row-sharing)

# an install made at an older OMLX_REF: take this repo's patches back out (newest first) so the checkout can move
unpatch_omlx() {
  local i p
  for (( i=${#OMLX_PATCHES[@]}; i>0; i-- )); do
    p="$REPO/patches/${OMLX_PATCHES[i-1]}.patch"
    git -C "$OMLX" apply --reverse --check "$p" 2>/dev/null && git -C "$OMLX" apply --reverse "$p" && echo "removed for the upgrade: ${OMLX_PATCHES[i-1]}"
  done
}

apply_patch() {
  local p="$REPO/patches/$1"
  if git -C "$OMLX" apply --reverse --check "$p" 2>/dev/null; then echo "already applied: $1"; return; fi
  git -C "$OMLX" apply "$p" && echo "applied: $1"
}

patch_omlx() {
  say "Applying the oMLX patches"
  apply_patch omlx-skip-namespace-tools.patch
  apply_patch omlx-mtp-draft-vocab.patch
  apply_patch omlx-anthropic-cache-friendly.patch
  apply_patch omlx-reply-tail.patch
  apply_patch omlx-anthropic-thinking-opt-in.patch
  apply_patch omlx-glimmer-tool-names.patch
  apply_patch omlx-glimmer-verify-speed.patch
  # verify-kernel tiling measured on a 40-core M3 Max; other chips keep oMLX's own value
  if [[ "$(sysctl -n machdep.cpu.brand_string)" == "Apple M3 Max" ]]; then
    apply_patch omlx-m3max-row-sharing.patch
  fi
}

fix_mlx_events() {
  say "Checking for the macOS one-shared-event bug"
  local probe="$PREFIX/build/shared_event_limit"
  mkdir -p "$PREFIX/build"
  clang -fobjc-arc -framework Metal -framework Foundation -o "$probe" "$REPO/tools/metal/shared_event_limit.m" 2>/dev/null
  if "$probe" 2 0 | grep -q "held 2/2"; then echo "not affected"; return; fi
  if "$PY" -c "import mlx.core as mx, sys; a = mx.ones((64, 64)); mx.eval(a @ a); mx.synchronize()" 2>/dev/null \
     && [[ -f "$PREFIX/build/.mlx-event-fix" ]]; then
    echo "patched MLX already installed"; return
  fi
  local ver; ver=$("$PY" -c "import mlx.core as mx; print(mx.__version__)")
  [[ "$ver" == 0.32.5 ]] || die "this macOS needs the MLX shared-event patch, which is made for MLX 0.32.5 (found $ver)"
  echo "affected: building MLX $ver with the fallback patch (~10 min)"
  local src="$PREFIX/build/mlx-$ver"
  [[ -d "$src" ]] || git clone --quiet --depth 1 --branch "v$ver" https://github.com/ml-explore/mlx.git "$src"
  git -C "$src" apply --reverse --check "$REPO/patches/mlx-0.32.5-shared-event-fallback.patch" 2>/dev/null \
    || git -C "$src" apply "$REPO/patches/mlx-0.32.5-shared-event-fallback.patch"
  "$PY" -m pip install --quiet cmake
  "$OMLX/.venv/bin/cmake" -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF \
    -DMLX_VERSION="$ver" >/dev/null
  "$OMLX/.venv/bin/cmake" --build "$src/build" --target mlx -j "$(sysctl -n hw.ncpu)" >/dev/null
  local lib; lib=$("$PY" -c "import mlx.core as mx, os; print(os.path.join(os.path.dirname(mx.__file__), 'lib', 'libmlx.dylib'))")
  [[ -f "$lib.orig" ]] || cp "$lib" "$lib.orig"
  cp "$src/build/libmlx.dylib" "$lib.new" && codesign -f -s - "$lib.new" 2>/dev/null && mv "$lib.new" "$lib"
  "$PY" -c "import mlx.core as mx; a = mx.ones((64, 64)); mx.eval(a @ a); mx.synchronize()" || die "patched MLX failed its smoke test"
  touch "$PREFIX/build/.mlx-event-fix"
  echo "patched libmlx installed (original kept as libmlx.dylib.orig)"
}

get_model() {
  has_qwen || return 0
  say "Getting the 8-bit checkpoint"
  mkdir -p "$MODELS"
  if [[ -n "$MODEL_SRC" ]]; then
    [[ -f "$MODEL_SRC/config.json" ]] || die "MODEL_SRC=$MODEL_SRC has no config.json"
    SRC="$MODEL_SRC"
  else
    # Served only when VARIANTS has q8; otherwise kept outside the model directory.
    if has_variant q8; then SRC="$MODELS/$SRC_NAME"; else SRC="$PREFIX/$SRC_NAME"; fi
    "$OMLX/.venv/bin/hf" download "$HF_REPO" --local-dir "$SRC"
  fi
  echo "source: $SRC"
}

get_drafter() {
  has_qwen || return 0
  [[ "$DRAFTER" == "mtp" ]] && return 0
  [[ "$DRAFTER" == "dflash2" ]] || die "DRAFTER must be dflash2 or mtp, not $DRAFTER"
  say "Getting the DFlash2 drafter (0.79 GB)"
  mkdir -p "$DRAFTER_DIR"
  "$OMLX/.venv/bin/hf" download "$DRAFTER_REPO" --revision "$DRAFTER_REV" --local-dir "$DRAFTER_DIR" >/dev/null
  [[ -f "$DRAFTER_DIR/model.safetensors" ]] || die "drafter download failed"
  echo "drafter: $DRAFTER_DIR"
}

get_glimmer() {
  has_glimmer || return 0
  local src="$PREFIX/glimmer-src/Muse-Glimmer-1.5-30B-INT4"
  if ! [[ -f "$MODELS/$GLIMMER_NAME/config.json" ]] || { has_variant glimmer-uncensored && ! [[ -f "$MODELS/$GLIMMER_UNC_NAME/config.json" ]]; }; then
    say "Getting Meta's Muse Glimmer 1.5 INT4 checkpoint (16 GB)"
    "$OMLX/.venv/bin/hf" download "$GLIMMER_REPO" --revision "$GLIMMER_REV" --local-dir "$src" --exclude '*.py' >/dev/null
  fi
  if has_variant glimmer && ! [[ -f "$MODELS/$GLIMMER_NAME/config.json" ]]; then
    say "Converting it to MLX (Meta's trained 4-bit codes, no requantization)"
    "$PY" -I "$REPO/tools/glimmer_int4_to_mlx.py" "$src" "$MODELS/$GLIMMER_NAME" | tail -1
  fi
  if has_variant glimmer-uncensored && ! [[ -f "$MODELS/$GLIMMER_UNC_NAME/config.json" ]]; then
    say "Building the uncensored variant (refusal direction removed)"
    "$PY" -I "$REPO/tools/glimmer_int4_to_mlx.py" "$src" "$MODELS/$GLIMMER_UNC_NAME" --abliterate "$REPO/data/glimmer-1.5-refusal-direction.safetensors" | tail -1
  fi
  if ! [[ -f "$GLIMMER_DRAFTER_DIR/config.json" ]]; then
    say "Getting Meta's INT4 Muse Glimmer DFlash-2 drafter (1.75 GB) and repacking it for MLX"
    local dsrc="$PREFIX/glimmer-src/Muse-Glimmer-1.5-30B-INT4-assistant"
    "$OMLX/.venv/bin/hf" download "$GLIMMER_DRAFTER_REPO" --revision "$GLIMMER_DRAFTER_REV" --local-dir "$dsrc" --exclude '*.py' >/dev/null
    "$PY" -I "$REPO/tools/glimmer_drafter_int4_to_mlx.py" "$dsrc" "$GLIMMER_DRAFTER_DIR" | tail -1
  fi
  [[ -f "$GLIMMER_DRAFTER_DIR/model.safetensors" ]] || die "Glimmer drafter download or repack failed"
}

get_nano() {
  has_variant nano-uncensored || return 0
  [[ -f "$MODELS/$NANO_NAME/model-00012-of-00012.safetensors" ]] && return 0
  say "Getting Mistral 5 Nano, abliterated, oQ4e (56 GB)"
  mkdir -p "$MODELS"
  "$OMLX/.venv/bin/hf" download "$NANO_REPO" --revision "$NANO_REV" --local-dir "$MODELS/$NANO_NAME" --exclude '*.py' >/dev/null
  [[ -f "$MODELS/$NANO_NAME/model-00012-of-00012.safetensors" ]] || die "Nano download failed"
}

build_variants() {
  local tools="$REPO/tools" work="$PREFIX/build" imatrix="$PREFIX/build/imatrix8.npz"
  mkdir -p "$work"
  if has_variant q6 || has_variant fast || has_variant q4; then
    if [[ ! -f "$imatrix" ]]; then
      say "Downloading the activation importance file (200 MB)"
      if curl -fL --retry 3 -o "$imatrix.part" "$IMATRIX_URL" \
          && [[ "$(shasum -a 256 "$imatrix.part" | cut -d' ' -f1)" == "$IMATRIX_SHA256" ]]; then
        mv "$imatrix.part" "$imatrix"
      else
        rm -f "$imatrix.part"
        (( MEM_GB >= 64 )) || die "could not download $IMATRIX_URL (or its checksum differs)"
        say "Measuring activation importance on the 8-bit model instead (~20 min)"
        (cd "$work" && "$PY" -I "$tools/collect_imatrix.py" "$SRC" "$imatrix" | grep -E '^entries' || true)
        [[ -f "$imatrix" ]] || die "imatrix collection failed"
      fi
    fi
  fi
  if has_variant q6 && [[ ! -f "$MODELS/$Q6_NAME/config.json" ]]; then
    say "Building the 6-bit model (~4 min)"
    (cd "$work" && "$PY" -I "$tools/requant_oq.py" "$SRC" "$MODELS/$Q6_NAME" 6 "$imatrix" | tail -1)
  fi
  if has_variant fast && [[ ! -f "$MODELS/$FAST_NAME/config.json" ]]; then
    say "Building the 4/6/8 model (~4 min)"
    (cd "$work" && EXPERT_BITS=4 EXPERT_DOWN_BITS=6 "$PY" -I "$tools/requant_oq.py" "$SRC" "$MODELS/$FAST_NAME" 6 "$imatrix" | tail -1)
  fi
  if has_variant q4 && [[ ! -f "$MODELS/$Q4_NAME/config.json" ]]; then
    say "Building the 4-bit model (~4 min)"
    (cd "$work" && "$PY" -I "$tools/requant_oq.py" "$SRC" "$MODELS/$Q4_NAME" 4 "$imatrix" | tail -1)
  fi
  if has_variant q8 && [[ "$SRC" != "$MODELS/$SRC_NAME" && ! -e "$MODELS/$SRC_NAME" ]]; then
    ln -s "$SRC" "$MODELS/$SRC_NAME"
  fi
}

server_env() {
  cat <<EOF
OMLX_ANTHROPIC_CACHE_FRIENDLY=1
OMLX_REPLY_TAIL=1
OMLX_ANTHROPIC_THINKING_OPT_IN=1
OMLX_SKIP_NAMESPACE_TOOLS=1
OMLX_MTP_DRAFT_VOCAB=$REPO/data/qwen4-draft-vocab.txt
OMLX_MTP_DRAFT_VOCAB_N=60000
EOF
}

start_server() {
  local args=(serve --model-dir "$MODELS" --base-path "$HOME/.omlx" --host 127.0.0.1 --port "$PORT"
              --api-key "$API_KEY" --paged-ssd-cache-max-size 20GB --log-level info)
  # Keep recent prompt-cache blocks in RAM: each agent turn restores ~0.5 GB of them.
  (( MEM_GB >= 64 )) && args+=(--hot-cache-max-size 8GB)
  if curl -sf "$BASE/health" >/dev/null; then
    say "A server already answers on $BASE; configuring it"
  elif [[ "$NO_LAUNCHD" == 1 ]]; then
    say "Starting the server on $BASE (background process)"
    mkdir -p "$PREFIX/logs"
    ( set -a; eval "$(server_env)"; set +a
      nohup "$OMLX/.venv/bin/omlx" "${args[@]}" > "$PREFIX/logs/omlx.log" 2>&1 & )
  else
    say "Installing the launchd service $LABEL on $BASE"
    local plist="$HOME/Library/LaunchAgents/$LABEL.plist" env_xml="" prog_xml=""
    while IFS='=' read -r k v; do env_xml+="    <key>$k</key><string>$v</string>"$'\n'; done < <(server_env)
    for a in "$OMLX/.venv/bin/omlx" "${args[@]}"; do prog_xml+="    <string>$a</string>"$'\n'; done
    mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
    cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
$prog_xml  </array>
  <key>EnvironmentVariables</key>
  <dict>
$env_xml  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$HOME/Library/Logs/$LABEL.log</string>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/$LABEL.log</string>
</dict>
</plist>
EOF
    plutil -lint "$plist" >/dev/null
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$plist"
  fi
  for _ in $(seq 1 180); do curl -sf "$BASE/health" >/dev/null && break; sleep 1; done
  curl -sf "$BASE/health" >/dev/null || die "the server did not come up on $BASE"
}

set_model() {  # model-id json-settings
  curl -sf -X PUT -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
    -d "$2" "$BASE/admin/api/models/$1/settings" >/dev/null || die "could not configure $1"
}

configure_models() {
  say "Configuring model names and the $DRAFTER drafter"
  curl -sf -X POST -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
    -d '{"allow_unauthenticated_inference": true}' "$BASE/admin/api/global-settings" >/dev/null
  # One request at a time: at agent context sizes (50K+ tokens) batched subagents decoded at ~25 tok/s each,
  # against ~83 tok/s for one request alone at the same total throughput (README, "Parallel requests")
  curl -sf -X POST -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
    -d '{"max_concurrent_requests": 1}' "$BASE/admin/api/global-settings" >/dev/null || true
  if glimmer_split || has_variant nano-uncensored; then  # two models stay loaded (or Nano alone, 57 GB); the balanced tier throttles prefill at that size
    curl -sf -X POST -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
      -d '{"memory_guard_tier": "aggressive"}' "$BASE/admin/api/global-settings" >/dev/null || true
  fi
  local common='"mtp_enabled": true, "dflash_enabled": false, "qwen4_ple_ssd_offload": true'
  if [[ "$DRAFTER" == "dflash2" ]]; then
    common="\"mtp_enabled\": false, \"dflash_enabled\": true, \"dflash_draft_model\": \"$DRAFTER_DIR\", \"qwen4_ple_ssd_offload\": true"
  fi
  # reasoning_effort low by default: Claude Code side requests and clients that send no effort reason briefly instead
  # of at the template default xhigh (HumanEval was measured at low)
  local gl_common="\"is_pinned\": false, \"mtp_enabled\": false, \"dflash_enabled\": true, \"dflash_draft_model\": \"$GLIMMER_DRAFTER_DIR\", \"chat_template_kwargs\": {\"reasoning_effort\": \"low\"}"
  if has_variant glimmer; then
    set_model "$GLIMMER_NAME" "{\"model_alias\": \"glimmer\", \"is_default\": $(has_qwen && echo false || echo true), $gl_common}"
    echo "glimmer -> $GLIMMER_NAME"
  fi
  if has_variant glimmer-uncensored; then
    set_model "$GLIMMER_UNC_NAME" "{\"model_alias\": \"glimmer-uncensored\", \"is_default\": $({ has_qwen || has_variant glimmer; } && echo false || echo true), $gl_common}"
    echo "glimmer-uncensored -> $GLIMMER_UNC_NAME"
  fi
  if has_variant nano-uncensored; then  # Mistral's recommended sampling; the model always reasons
    set_model "$NANO_NAME" "{\"model_alias\": \"nano-uncensored\", \"is_default\": $({ has_qwen || has_glimmer; } && echo false || echo true), \"is_pinned\": false, \"mtp_enabled\": true, \"temperature\": 1.0, \"top_p\": 1.0, \"min_p\": 0.005}"
    echo "nano-uncensored -> $NANO_NAME"
  fi
  has_qwen || return 0
  local default=""
  if has_variant q6; then default="$Q6_NAME"; elif has_variant fast; then default="$FAST_NAME"
  elif has_variant q4; then default="$Q4_NAME"; else default="$SRC_NAME"; fi
  if has_variant q4 && [[ "$default" != "$Q4_NAME" ]]; then
    set_model "$Q4_NAME" "{\"model_alias\": \"qwen4-q4\", \"is_default\": false, \"is_pinned\": false, $common}"
  fi
  if has_variant fast && [[ "$default" != "$FAST_NAME" ]]; then
    set_model "$FAST_NAME" "{\"model_alias\": \"qwen4-fast\", \"is_default\": false, \"is_pinned\": false, $common}"
  fi
  if has_variant q8 && [[ "$default" != "$SRC_NAME" ]]; then
    set_model "$SRC_NAME" "{\"model_alias\": \"qwen4-q8\", \"is_default\": false, \"is_pinned\": false, $common}"
  fi
  set_model "$default" "{\"model_alias\": \"qwen4\", \"is_default\": true, \"is_pinned\": true, $common}"
  curl -sf -X POST -H "Authorization: Bearer $API_KEY" "$BASE/admin/api/models/$default/load" >/dev/null || true
  echo "qwen4 -> $default"
}

install_launchers() {
  say "Installing launchers"
  mkdir -p "$HOME/.local/bin"
  sed "s#127.0.0.1:11435#127.0.0.1:$PORT#g; s#com.rekar.qwen4-omlx#$LABEL#g" "$REPO/examples/claude-qwen" > "$HOME/.local/bin/claude-qwen"
  chmod +x "$HOME/.local/bin/claude-qwen"
  echo "claude-qwen -> ~/.local/bin/claude-qwen"
  local gl split=0
  # With 96 GB or more, Glimmer launchers run subagents (Explore included) and Claude Code's background
  # requests (titles, summaries) on Qwen4, which stays loaded next to Glimmer. Behind a gateway the built-in
  # Explore agent otherwise runs on the opus-tier model, so CLAUDE_CODE_SUBAGENT_MODEL_FORCE is needed.
  glimmer_split && split=1
  for gl in glimmer glimmer-uncensored; do
    has_variant "$gl" || continue
    local name="Muse Glimmer 1.5 (local)"; [[ "$gl" == glimmer-uncensored ]] && name="Muse Glimmer 1.5 uncensored (local)"
    GL="$gl" SPLIT="$split" NAME="$name" perl -pe '
      s/(=|--model )qwen4(?![-\w])/$1$ENV{GL}/g;
      s/^# Claude Code on the local Qwen4 model/# Claude Code on local Muse Glimmer 1.5/;
      s/^(export ANTHROPIC_CUSTOM_MODEL_OPTION_NAME=).*/$1"$ENV{NAME}"/;
      if ($ENV{SPLIT}) {
        s/^# every tier on the one loaded model.*/# main work on Glimmer; subagents (Explore included) and the haiku tier (titles, summaries) on Qwen4, loaded next to it/;
        s/ANTHROPIC_DEFAULT_HAIKU_MODEL=\S+/ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4/;
        s/ CLAUDE_CODE_SUBAGENT_MODEL=\S+/ CLAUDE_CODE_SUBAGENT_MODEL=qwen4 CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1/;
      }' "$HOME/.local/bin/claude-qwen" > "$HOME/.local/bin/claude-$gl"
    chmod +x "$HOME/.local/bin/claude-$gl"
    echo "claude-$gl -> ~/.local/bin/claude-$gl"
  done
  if has_variant nano-uncensored; then
    SPLIT=$(nano_split && echo 1 || echo 0) perl -pe '
      s/(=|--model )qwen4(?![-\w])/$1nano-uncensored/g;
      s/^# Claude Code on the local Qwen4 model/# Claude Code on local Mistral 5 Nano uncensored/;
      s/^(export ANTHROPIC_CUSTOM_MODEL_OPTION_NAME=).*/$1"Mistral 5 Nano uncensored (local)"/;
      if ($ENV{SPLIT}) {
        s/^# every tier on the one loaded model.*/# main work on Nano; subagents (Explore included) and the haiku tier (titles, summaries) on Qwen4, loaded next to it/;
        s/ANTHROPIC_DEFAULT_HAIKU_MODEL=\S+/ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4/;
        s/ CLAUDE_CODE_SUBAGENT_MODEL=\S+/ CLAUDE_CODE_SUBAGENT_MODEL=qwen4 CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1/;
      }
      $_ .= "# a cold 57 GB load plus a long first prompt can pass the 5-minute first-response limit for custom URLs\nexport CLAUDE_STREAM_IDLE_TIMEOUT_MS=900000\n" if /^export CLAUDE_CODE_ATTRIBUTION_HEADER=/;
      ' "$HOME/.local/bin/claude-qwen" > "$HOME/.local/bin/claude-nano-uncensored"
    chmod +x "$HOME/.local/bin/claude-nano-uncensored"
    echo "claude-nano-uncensored -> ~/.local/bin/claude-nano-uncensored"
  fi
  mkdir -p "$HOME/.codex"
  if [[ ! -f "$HOME/.codex/qwen.config.toml" ]]; then
    cat > "$HOME/.codex/qwen.config.toml" <<EOF
# Local Qwen4 through oMLX ($BASE). Use: codex --profile qwen
model_provider = "qwen-local"
model = "qwen4"
model_reasoning_effort = "high"
model_context_window = 262144

[model_providers.qwen-local]
name = "Qwen4 local (oMLX)"
base_url = "$BASE/v1"
wire_api = "responses"
request_max_retries = 2
stream_idle_timeout_ms = 1800000
EOF
    echo "codex profile -> ~/.codex/qwen.config.toml"
  fi
  mkdir -p "$HOME/.config/goose/custom_providers"
  cat > "$HOME/.config/goose/custom_providers/omlx_qwen4.json" <<EOF
{
  "name": "omlx_qwen4",
  "engine": "openai",
  "display_name": "Local Qwen4 (oMLX)",
  "description": "Qwen4-35B-A3B on this Mac via oMLX at $BASE",
  "api_key_env": "OMLX_QWEN4_API_KEY",
  "base_url": "$BASE/v1/chat/completions",
  "models": [
    {"name": "qwen4", "context_limit": 262144},
    {"name": "qwen4-fast", "context_limit": 262144},
    {"name": "qwen4-q8", "context_limit": 262144},
    {"name": "qwen4-q4", "context_limit": 262144},
    {"name": "glimmer", "context_limit": 262144},
    {"name": "glimmer-uncensored", "context_limit": 262144}
  ],
  "supports_streaming": true,
  "requires_auth": false
}
EOF
  echo "goose provider -> ~/.config/goose/custom_providers/omlx_qwen4.json"
}

smoke_test() {
  say "Smoke test"
  local t0 t1 out
  t0=$("$PY" -c 'import time; print(time.time())')
  out=$(curl -sf "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model": "'"$(has_qwen && echo qwen4 || { has_variant glimmer && echo glimmer || { has_variant glimmer-uncensored && echo glimmer-uncensored || echo nano-uncensored; }; })"'",
    "messages": [{"role": "user", "content": "Write a Python function that checks whether a number is prime, with a docstring."}],
    "max_tokens": 300, "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}') || die "chat request failed"
  t1=$("$PY" -c 'import time; print(time.time())')
  "$PY" -c "import json, sys; d = json.loads(sys.argv[1]); u = d['usage']; print(f\"{u['completion_tokens']} tokens in {float(sys.argv[3]) - float(sys.argv[2]):.1f}s (includes load/prefill), {u.get('generation_tokens_per_second', 0):.0f} tok/s decode\")" "$out" "$t0" "$t1"
  echo
  local launchers="claude-qwen   |   codex --profile qwen"
  has_variant glimmer && launchers="$launchers   |   claude-glimmer"
  has_variant glimmer-uncensored && launchers="$launchers   |   claude-glimmer-uncensored"
  has_variant nano-uncensored && launchers="$launchers   |   claude-nano-uncensored"
  has_qwen || launchers="${launchers#claude-qwen   |   codex --profile qwen   |   }"
  echo "Done. Try: $launchers   |   chat at $BASE/admin/chat (admin key: $API_KEY)"
}

warm_caches() {  # one short request per agent, so its opening prompt is cached before the first real session
  say "Caching the Claude Code and Codex opening prompts"
  local dir; dir=$(mktemp -d)
  limited() { perl -e 'alarm shift; exec @ARGV' "$@"; }   # macOS has no timeout(1)
  if command -v claude >/dev/null && has_qwen; then
    if (cd "$dir" && limited 300 "$HOME/.local/bin/claude-qwen" -p "Reply with just OK." </dev/null >/dev/null 2>&1); then
      echo "claude-qwen: cached"; else echo "claude-qwen: skipped (the first session will take ~20 s instead)"; fi
  fi
  if command -v codex >/dev/null && has_qwen; then
    if (cd "$dir" && limited 300 codex exec --profile qwen --skip-git-repo-check "Reply with just OK." </dev/null >/dev/null 2>&1); then
      echo "codex: cached"; else echo "codex: skipped (the first session will take ~11 s instead)"; fi
  fi
  rm -rf "$dir"
}

check_system
install_omlx
patch_omlx
fix_mlx_events
get_model
get_drafter
get_glimmer
get_nano
build_variants
start_server
configure_models
install_launchers
smoke_test
warm_caches
