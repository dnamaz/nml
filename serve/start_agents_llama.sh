#!/bin/bash
# NML Agent Pipeline — Startup Script (macOS / Windows Git Bash)
#
# Starts the think model and code model (both llama-server + GGUF) and
# the NML server for the validated code generation pipeline.
#
# Models:
#   Think: nml-think-qwen3-4b Q8_0 via llama-server (architecture planning)
#   Code:  nml-1.5b-v0.11-phase8-anchored-bk F16 via llama-server (94.6%/98.9%/94.6%/93.5%)
#
# The two models run on DIFFERENT backends by design:
#   think -> CUDA (Qwen3-4B has hidden_size=2560, which trips the SYCL
#            GGML_ASSERT(block_num_y % num_subgroups == 0) crash in mmvq.cpp
#            for any quantized Qwen3 GGUF — see TRAINING_HISTORY.md)
#   code  -> SYCL (Arc Pro B50), leaving the 5070 Ti free for think
#
# Usage:
#   ./start_agents_llama.sh                       # defaults (think=cuda, code=sycl)
#   ./start_agents_llama.sh --llama /path/to/llama-server
#   ./start_agents_llama.sh --code-backend vulkan --code-device Vulkan0
#   ./start_agents_llama.sh --no-think            # code model only
#   ./start_agents_llama.sh --code-model /path/to/model
#
# Environment:
#   NML_LLAMA_SERVER    Full path to a llama-server binary (overrides both)
#   NML_LLAMA_DIR       Directory containing llama-server (overrides both)
#   NML_LLAMA_ROOTS     ':'-separated dirs holding per-backend subdirs
#                       (default: /c/llama.cpp:/g/LLMs)
#   NML_THINK_BACKEND   cuda | vulkan | sycl       (default: cuda)
#   NML_THINK_DEVICE    e.g. CUDA0                 (default: CUDA0)
#   NML_CODE_BACKEND    cuda | vulkan | sycl       (default: sycl)
#   NML_CODE_DEVICE     e.g. SYCL0                 (default: SYCL0)
#   NML_READY_TIMEOUT   seconds to wait per service (default: 180)

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/serve/logs"

PORT_SERVER=8082
PORT_THINK=8084
PORT_CODE=8086

# ── Model paths ─────────────────────────────────────────────────────────
# Think model: nml-think-qwen3-4b (Run 16) — Qwen3-4B + 3,423 planning pairs,
# final loss 0.036 / token accuracy 99.05%.
# Do NOT use models/nml-think-v2-merged: that is the older Qwen3.5 checkpoint
# whose directory carries the upstream Jackrong model card, and under the think
# system prompt it parrots the template placeholder instead of planning.
THINK_MODEL="$ROOT/nml-model-training/output/nml-think-qwen3-4b/model-q8_0-v2.gguf"
if [ ! -f "$THINK_MODEL" ]; then
    THINK_MODEL="$ROOT/nml-model-training/output/nml-think-qwen3-4b/model-q8_0.gguf"
fi
# Production code model: v0.11-phase8-anchored-bk (Run 23)
#   92-prompt eval: opcode 94.6 / grammar 98.9 / exec 94.6 / semantic 93.5
#   value fixtures: 8/12 (66.7%)
# Alternative: v0.11-phase8-drill2 (Run 26) trades ~2 pts semantic for better
# v0.11-opcode accuracy (value 9/12) — swap with --code-model if needed.
#
# Do NOT point this at v0.15.0: it is a pre-v0.11 lineage (phase6-v2 + 4/22
# adapters) and scores 88.0 / 78.3 / 68.5 / 60.9, value 6/12. See
# TRAINING_HISTORY.md "v0.15.0 audit".
CODE_MODEL="$ROOT/nml-model-training/output/nml-1.5b-v0.11-phase8-anchored-bk-merged/model-f16.gguf"
# Fallback to phase6-v2 if the production model is missing
if [ ! -f "$CODE_MODEL" ]; then
    CODE_MODEL="$ROOT/nml-model-training/output/nml-1.5b-phase6-v2/model-f16.gguf"
fi

# ── Defaults ────────────────────────────────────────────────────────────
# Resolution order: --llama > $NML_LLAMA_SERVER > $NML_LLAMA_DIR >
#                   <root>/<backend> across $NML_LLAMA_ROOTS > PATH
LLAMA_SERVER="${NML_LLAMA_SERVER:-}"
LLAMA_ROOTS="${NML_LLAMA_ROOTS:-/c/llama.cpp:/g/LLMs}"

# Per-model backend + GPU. Think and code deliberately differ — see header.
THINK_BACKEND="${NML_THINK_BACKEND:-cuda}"
THINK_DEVICE="${NML_THINK_DEVICE:-CUDA0}"
CODE_BACKEND="${NML_CODE_BACKEND:-sycl}"
CODE_DEVICE="${NML_CODE_DEVICE:-SYCL0}"
NO_THINK=false
ADVISOR_LLM="https://api.anthropic.com"
ADVISOR_MODEL=""

# ── Parse arguments ─────────────────────────────────────────────────────
while [ $# -gt 0 ]; do
    case "$1" in
        --llama)          LLAMA_SERVER="$2"; shift 2 ;;
        --think-backend)  THINK_BACKEND="$2"; shift 2 ;;
        --think-device)   THINK_DEVICE="$2"; shift 2 ;;
        --code-backend)   CODE_BACKEND="$2"; shift 2 ;;
        --code-device)    CODE_DEVICE="$2"; shift 2 ;;
        --think-model)    THINK_MODEL="$2"; shift 2 ;;
        --code-model)     CODE_MODEL="$2"; shift 2 ;;
        --think-port)     PORT_THINK="$2"; shift 2 ;;
        --code-port)      PORT_CODE="$2"; shift 2 ;;
        --server-port)    PORT_SERVER="$2"; shift 2 ;;
        --no-think)       NO_THINK=true; shift ;;
        --advisor-llm)    ADVISOR_LLM="$2"; shift 2 ;;
        --advisor-model)  ADVISOR_MODEL="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "  --llama PATH         Path to llama-server (default: auto-detected per backend)"
            echo "  --think-backend NAME cuda | vulkan | sycl (default: $THINK_BACKEND)"
            echo "  --think-device DEV   GPU for think, e.g. CUDA0 (default: $THINK_DEVICE)"
            echo "  --code-backend NAME  cuda | vulkan | sycl (default: $CODE_BACKEND)"
            echo "  --code-device DEV    GPU for code, e.g. SYCL0 (default: $CODE_DEVICE)"
            echo "  --think-model PATH   Think model GGUF (default: nml-think-qwen3-4b/model-q8_0-v2.gguf)"
            echo "  --code-model PATH    Code model GGUF (default: v0.11-phase8-anchored-bk-merged/model-f16.gguf)"
            echo "  --think-port PORT    Think model port (default: 8084)"
            echo "  --code-port PORT     Code model port (default: 8086)"
            echo "  --server-port PORT   NML server port (default: 8082)"
            echo "  --no-think           Don't start the think model"
            echo "  --advisor-llm URL    High-reasoning LLM for ML Advisor"
            echo "                       (e.g. https://api.anthropic.com)"
            echo "  --advisor-model NAME Model for advisor (e.g. claude-sonnet-4-20250514)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ── Anthropic API key check ─────────────────────────────────────────────
if echo "$ADVISOR_LLM" | grep -qi "anthropic"; then
    if [ -z "$ANTHROPIC_API_KEY" ]; then
        echo "ERROR: ANTHROPIC_API_KEY environment variable is not set."
        echo "  The advisor LLM ($ADVISOR_LLM) requires an Anthropic API key."
        echo "  Set it with: export ANTHROPIC_API_KEY='sk-ant-...'"
        exit 1
    fi
fi

# ── Locate llama-server ─────────────────────────────────────────────────
# Takes the backend as $1, since think and code use different builds.
# Checks both bare and .exe names so the same script works under Git Bash.
find_llama_server() {
    local backend="$1"
    local cand root dir

    # An explicit binary/dir overrides per-backend lookup for both models
    if [ -n "$LLAMA_SERVER" ]; then
        echo "$LLAMA_SERVER"; return 0
    fi
    if [ -n "$NML_LLAMA_DIR" ]; then
        for cand in "$NML_LLAMA_DIR/llama-server" "$NML_LLAMA_DIR/llama-server.exe"; do
            [ -x "$cand" ] && { echo "$cand"; return 0; }
        done
    fi

    local IFS=:
    for root in $LLAMA_ROOTS; do
        [ -d "$root" ] || continue
        # /c/llama.cpp/cuda  and  /g/LLMs/llama-cuda  are both in use
        for dir in "$root/$backend" "$root/llama-$backend" "$root"; do
            for cand in "$dir/llama-server" "$dir/llama-server.exe"; do
                [ -x "$cand" ] && { echo "$cand"; return 0; }
            done
        done
    done

    # Fall back to PATH (brew install llama.cpp on macOS)
    command -v llama-server 2>/dev/null && return 0
    return 1
}

# Resolve one binary per model role
require_server() {
    local role="$1" backend="$2" resolved
    resolved="$(find_llama_server "$backend")" || true
    if [ -z "$resolved" ] || { [ ! -x "$resolved" ] && ! command -v "$resolved" &>/dev/null; }; then
        echo "ERROR: llama-server for $role not found (backend '$backend')"
        echo "  Searched: $LLAMA_ROOTS"
        echo "  macOS:   brew install llama.cpp"
        echo "  Windows: export NML_LLAMA_DIR=/c/llama.cpp/$backend"
        echo "  Or set:  --llama /path/to/llama-server"
        return 1
    fi
    echo "$resolved"
}

# ── Validation ──────────────────────────────────────────────────────────
CODE_SERVER="$(require_server "code model" "$CODE_BACKEND")" || { echo "$CODE_SERVER"; exit 1; }
THINK_SERVER=""
if ! $NO_THINK; then
    THINK_SERVER="$(require_server "think model" "$THINK_BACKEND")" || { echo "$THINK_SERVER"; exit 1; }
fi

if [ ! -f "$CODE_MODEL" ]; then
    echo "  ERROR: Code model not found: $CODE_MODEL"
    exit 1
fi

PIDS=()

cleanup() {
    echo ""
    echo "  Shutting down agent services..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null
    echo "  All services stopped."
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"

# Extra llama-server args, kept in arrays so the '*' below is never
# glob-expanded against the working directory. Built per model because the
# two roles use different binaries and different GPUs.
THINK_ARGS=()
CODE_ARGS=()

[ -n "$THINK_DEVICE" ] && THINK_ARGS+=(--device "$THINK_DEVICE")
[ -n "$CODE_DEVICE" ]  && CODE_ARGS+=(--device "$CODE_DEVICE")

# The CORS flag was renamed --cors -> --cors-origins, and newer builds already
# default to '*'. Probe each binary rather than hardcode, since the Mac and
# Windows boxes (and the per-backend builds) are different llama.cpp vintages.
cors_flag_for() {
    local help
    help="$("$1" --help 2>&1 || true)"
    if echo "$help" | grep -q -- '--cors-origins'; then
        echo "--cors-origins"
    elif echo "$help" | grep -qE -- '--cors[[:space:]]'; then
        echo "--cors"
    fi
}

CODE_CORS="$(cors_flag_for "$CODE_SERVER")"
[ -n "$CODE_CORS" ] && CODE_ARGS+=("$CODE_CORS" '*')
if [ -n "$THINK_SERVER" ]; then
    THINK_CORS="$(cors_flag_for "$THINK_SERVER")"
    [ -n "$THINK_CORS" ] && THINK_ARGS+=("$THINK_CORS" '*')
fi

# ── Status ──────────────────────────────────────────────────────────────
echo ""
echo "  NML Agent Pipeline"
echo "  =========================================="
echo "  Think model:  $(basename "$THINK_MODEL")"
echo "     backend:   $THINK_BACKEND on ${THINK_DEVICE:-auto}  ($THINK_SERVER)"
echo "  Code model:   $(basename "$CODE_MODEL")"
echo "     backend:   $CODE_BACKEND on ${CODE_DEVICE:-auto}  ($CODE_SERVER)"
echo "  Think port:   $PORT_THINK"
echo "  Code port:    $PORT_CODE"
echo "  Server port:  $PORT_SERVER"
echo ""

# ── Start Think Model (llama-server + GGUF) ──────────────────────────
if ! $NO_THINK; then
    if [ -f "$THINK_MODEL" ]; then
        echo "  Starting Think Model on :$PORT_THINK ($THINK_BACKEND/${THINK_DEVICE:-auto})..."
        "$THINK_SERVER" \
            -m "$THINK_MODEL" \
            --chat-template chatml \
            -c 4096 \
            --port "$PORT_THINK" \
            --host 127.0.0.1 \
            -ngl 99 \
            "${THINK_ARGS[@]}" \
            > "$LOG_DIR/think_llama.log" 2>&1 &
        PIDS+=($!)
        echo "  Think model PID: $!"
        sleep 2
    else
        echo "  WARN: Think model not found: $THINK_MODEL"
        echo "         Continuing without think model."
    fi
fi

# ── Start Code Model (llama-server + GGUF) ───────────────────────────
if [ -f "$CODE_MODEL" ]; then
    echo "  Starting Code Model (1.5B f16) on :$PORT_CODE ($CODE_BACKEND/${CODE_DEVICE:-auto})..."
    "$CODE_SERVER" \
        -m "$CODE_MODEL" \
        --chat-template chatml \
        -c 4096 \
        --port "$PORT_CODE" \
        --host 127.0.0.1 \
        -ngl 99 \
        "${CODE_ARGS[@]}" \
        > "$LOG_DIR/code_llama.log" 2>&1 &
    PIDS+=($!)
    echo "  Code model PID: $!"
    sleep 2
else
    echo "  WARN: Code model not found: $CODE_MODEL"
    echo "         Continuing without code model."
fi

# ── Start NML Server (proxying to code model llama-server) ───────────
ADVISOR_FLAG=""
if [ -n "$ADVISOR_LLM" ]; then
    ADVISOR_FLAG="--advisor-llm $ADVISOR_LLM"
fi
if [ -n "$ADVISOR_MODEL" ]; then
    ADVISOR_FLAG="$ADVISOR_FLAG --advisor-model $ADVISOR_MODEL"
fi
echo "  Starting NML Server on :$PORT_SERVER (proxy to code model on :$PORT_CODE)..."
python3 -u "$PROJECT_ROOT/serve/nml_server.py" --http --port "$PORT_SERVER" \
    --model "http://127.0.0.1:$PORT_CODE" \
    --think-model "http://127.0.0.1:$PORT_THINK" \
    $ADVISOR_FLAG \
    > "$LOG_DIR/server.log" 2>&1 &
PIDS+=($!)
echo "  Server PID: $!"

# ── Wait for services ────────────────────────────────────────────────
echo "  Waiting for services..."

# Large GGUFs can take a while to land on the GPU — the Q8_0 think model
# needs ~35s on SYCL, well past the old 30s deadline.
READY_TIMEOUT="${NML_READY_TIMEOUT:-180}"

wait_for() {
    local url=$1 name=$2
    for i in $(seq 1 "$READY_TIMEOUT"); do
        if curl -sf "$url" >/dev/null 2>&1; then
            echo "  $name ready (${i}s)"
            return 0
        fi
        sleep 1
    done
    echo "  WARNING: $name did not become ready within ${READY_TIMEOUT}s"
    return 1
}

# '|| true' matters: without it, set -e turns one slow service into a full
# teardown of the healthy ones.
if ! $NO_THINK && [ -f "$THINK_MODEL" ]; then
    wait_for "http://localhost:$PORT_THINK/health" "Think Model" || true
fi
if [ -f "$CODE_MODEL" ]; then
    wait_for "http://localhost:$PORT_CODE/health" "Code Model" || true
fi
wait_for "http://localhost:$PORT_SERVER/health" "NML Server" || true

echo ""
echo "  ═══════════════════════════════════════════"
echo "  NML Agent Services — Ready"
echo "  ═══════════════════════════════════════════"
echo ""
echo "  Pipeline UI:    http://localhost:$PORT_SERVER"
if ! $NO_THINK && [ -f "$THINK_MODEL" ]; then
    echo "  Think model:    http://localhost:$PORT_THINK  ($(basename "$THINK_MODEL"))"
fi
if [ -f "$CODE_MODEL" ]; then
    echo "  Code model:     http://localhost:$PORT_CODE  ($(basename "$CODE_MODEL"))"
fi
if [ -n "$ADVISOR_LLM" ]; then
    echo "  ML Advisor:     $ADVISOR_LLM"
else
    echo "  ML Advisor:     KB-only (use --advisor-llm URL for cloud LLM)"
fi
echo "  Advise API:     POST http://localhost:$PORT_SERVER/advise"
echo "  Validated gen:  POST http://localhost:$PORT_SERVER/generate_validated"
echo "  Logs:           $LOG_DIR/"
echo ""
echo "  Press Ctrl+C to stop all services."
echo ""

wait
