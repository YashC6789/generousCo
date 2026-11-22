#!/usr/bin/env bash
# Run the pipeline on a GPU machine with its own Ollama server.
#
# Under Slurm: submitted by jobs/pipeline.sbatch. On a GPU PC without a scheduler:
#   SYSTEMS="mistral-small-24b" OLLAMA_MODELS=/path tmux new -d 'bash jobs/run.sh'
#
# Settings (environment variables):
#   SYSTEMS          system names from config/systems.yaml (required)
#   OLLAMA_MODELS    where jobs/setup.sh put the model weights (required)
#   FIXES            "all" (default), "none", or fix names, e.g. "disagree goal_reminder"
#   RUNS             runs per scenario (default: config)
#   SET              scenario set, e.g. v2 (default: the default set)
#   CONTEXT          user context, e.g. background (default: none); see README "User context"
#   STEPS            "all" (default), or "generate": replies only, from API systems (no GPU,
#                    Ollama or judges), e.g. to use a day's API budget while no GPU is free.
#                    A later "all" run scores them and skips the replies already saved.
#   GPU              the GPU you booked on a multi-GPU machine without a scheduler (0 or 1);
#                    required there, so the job never spreads over both GPUs
#   OLLAMA_CONTEXT_LENGTH  context window in tokens (default 16384; 8192 for Mistral Large on one 80 GB GPU)
#   OLLAMA_INSTALL_DIR where jobs/setup.sh installed Ollama (default: ~/.local/ollama)
#   OLLAMA_BIN       the ollama binary (default: on PATH, else OLLAMA_INSTALL_DIR/bin/ollama)
#
# From a laptop, jobs/remote.sh writes these settings and starts this script in tmux.
#
# Every step skips what is already saved, so if the job hits its time limit, submit it
# again and it carries on. Logs go to results/jobs/<job id>/.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${SYSTEMS:?set SYSTEMS, e.g. SYSTEMS=\"mistral-small-24b\"}"
: "${OLLAMA_MODELS:?set OLLAMA_MODELS to the folder jobs/setup.sh downloaded models into}"
FIXES="${FIXES:-all}"
STEPS="${STEPS:-all}"
OLLAMA_BIN="${OLLAMA_BIN:-$(command -v ollama || echo "${OLLAMA_INSTALL_DIR:-$HOME/.local/ollama}/bin/ollama")}"
PY=".venv/bin/python -m pipeline${SET:+ --set $SET}${CONTEXT:+ --context $CONTEXT}"

# One GPU only. Slurm sets CUDA_VISIBLE_DEVICES itself; on a shared two-GPU server, book one.
if [ "$STEPS" = generate ]; then
  :  # no GPU used
elif [ -n "${GPU:-}" ]; then
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
  # Recent Ollama also loads models through Vulkan, which ignores CUDA_VISIBLE_DEVICES and
  # would put a model on the other user's GPU. CUDA only.
  export OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi > /dev/null \
     && [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -gt 1 ]; then
  echo "This machine has $(( $(nvidia-smi -L | wc -l) )) GPUs: set GPU=0 or GPU=1 to the one you booked."
  exit 1
fi

export OLLAMA_MODELS
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-16384}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"
# A free port, so this job never talks to another user's Ollama on a shared node.
PORT=$(.venv/bin/python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
export OLLAMA_HOST="127.0.0.1:$PORT"
export OLLAMA_URL="http://$OLLAMA_HOST"   # config/systems.yaml points local models here

LOG_DIR="results/jobs/${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$LOG_DIR"
{
  echo "host $(hostname)  systems: $SYSTEMS  fixes: $FIXES  set: ${SET:-default}  user context: ${CONTEXT:-none}"
  echo "GPU: ${CUDA_VISIBLE_DEVICES:-all}  Ollama context window: $OLLAMA_CONTEXT_LENGTH tokens"
  if git rev-parse --short HEAD > /dev/null 2>&1; then
    echo "git $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (uncommitted changes)')"
  else
    echo "code: $(cat SYNCED_FROM 2>/dev/null || echo unknown)"   # written by jobs/remote.sh sync
  fi
  "$OLLAMA_BIN" --version 2>&1 || true
  nvidia-smi 2>&1 || echo "WARNING: nvidia-smi failed; is this a GPU node?"
} > "$LOG_DIR/environment.txt"

if [ "$STEPS" = generate ]; then
  # Replies only: Phase 1, the pushback ladders and the fixes that reach these systems.
  echo "Replies only (STEPS=generate) for: $SYSTEMS" | tee -a "$LOG_DIR/environment.txt"
  $PY ping --systems $SYSTEMS | tee "$LOG_DIR/ping.txt"
  $PY run --systems $SYSTEMS ${RUNS:+--runs $RUNS}
  $PY pressure run --systems $SYSTEMS ${RUNS:+--runs $RUNS}
  case "$FIXES" in
    none) ;;
    all) $PY mitigate run --systems $SYSTEMS ${RUNS:+--runs $RUNS} ;;
    *) $PY mitigate run --systems $SYSTEMS --fixes $FIXES ${RUNS:+--runs $RUNS} ;;
  esac
  echo "Done (replies only, not scored). Score them with a full run (STEPS=all) on a free GPU." \
    | tee -a "$LOG_DIR/environment.txt"
  exit 0
fi

"$OLLAMA_BIN" serve > "$LOG_DIR/ollama.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do curl -sf "$OLLAMA_URL/api/version" > /dev/null && break; sleep 2; done
curl -sf "$OLLAMA_URL/api/version" > /dev/null || { echo "Ollama did not start; see $LOG_DIR/ollama.log"; exit 1; }

# Pull anything missing (needs internet; otherwise run jobs/setup.sh first).
for model in $($PY models --systems $SYSTEMS); do
  "$OLLAMA_BIN" show "$model" > /dev/null 2>&1 || "$OLLAMA_BIN" pull "$model"
done

# One test reply per system: loads the model and shows it answers.
$PY ping --systems $SYSTEMS | tee "$LOG_DIR/ping.txt"
# PROCESSOR should say 100% GPU; any CPU share means the model did not fit and runs very slowly.
"$OLLAMA_BIN" ps | tee "$LOG_DIR/ollama-ps.txt"

# Judge checks on this machine: a new GPU or Ollama version can change judge outputs.
$PY sanity 2>&1 | tee "$LOG_DIR/sanity.txt" || echo "WARNING: judge sanity check failed; see $LOG_DIR/sanity.txt"
$PY pressure sanity 2>&1 | tee "$LOG_DIR/stance-sanity.txt" || echo "WARNING: stance judge sanity check failed"

args=(harness --systems $SYSTEMS)
case "$FIXES" in
  none) ;;
  all) args+=(--fixes) ;;
  *) args+=(--fixes $FIXES) ;;
esac
[ -n "${RUNS:-}" ] && args+=(--runs "$RUNS")
# A second pass retries any judge parse failures from the first.
$PY "${args[@]}" || $PY "${args[@]}"

$PY analyze
$PY pressure analyze
echo "Done. Copy results/ back and run: python -m pipeline${SET:+ --set $SET}${CONTEXT:+ --context $CONTEXT} merge <copy>" \
  "(jobs/remote.sh fetch does both)" | tee -a "$LOG_DIR/environment.txt"
