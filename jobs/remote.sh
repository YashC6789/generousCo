#!/usr/bin/env bash
# Run the pipeline on a shared GPU server (no scheduler) from your laptop.
#
# Edit code on the laptop; this copies it to the server, starts jobs/run.sh in tmux on the GPU
# you booked, and brings the results back. The job keeps running if your SSH connection drops.
#
#   cp jobs/remote.env.example jobs/remote.env   # once, then fill it in (git-ignored)
#
#   bash jobs/remote.sh check     # SSH works; GPUs, disk, tmux and internet on the server
#   bash jobs/remote.sh setup     # once per server: copy the code, venv, Ollama, model downloads
#   bash jobs/remote.sh launch    # copy the code, then start the job in tmux on your GPU
#   bash jobs/remote.sh status    # running or not, the last lines of its log, GPU use
#   bash jobs/remote.sh attach    # watch it live (detach again with Ctrl-b d)
#   bash jobs/remote.sh fetch     # copy results/ back to remote-results/ and merge them in
#   bash jobs/remote.sh stop      # stop the job (its Ollama server stops with it)
#   bash jobs/remote.sh sync      # only copy the code
#   bash jobs/remote.sh send-env  # copy .env (API keys) to the server, readable by you only
#
# DRY_RUN=1 prints every command instead of running it. REMOTE_CONF=path uses another settings file.
set -euo pipefail
cd "$(dirname "$0")/.."

CONF="${REMOTE_CONF:-jobs/remote.env}"
[ -f "$CONF" ] || { echo "No $CONF yet: cp jobs/remote.env.example $CONF and fill it in."; exit 1; }
set -a
# shellcheck disable=SC1090
. "$CONF"
set +a
: "${GT_HOST:?set GT_HOST in $CONF (the Host name from your ~/.ssh/config)}"
: "${REMOTE_DIR:?set REMOTE_DIR in $CONF}"
: "${OLLAMA_MODELS:?set OLLAMA_MODELS in $CONF}"
: "${SYSTEMS:?set SYSTEMS in $CONF}"
SESSION="${SESSION:-sycophancy}"
# Settings handed to jobs/setup.sh and jobs/run.sh on the server.
JOB_VARS=(SYSTEMS OLLAMA_MODELS OLLAMA_INSTALL_DIR VENV GPU SET CONTEXT FIXES RUNS STEPS OLLAMA_CONTEXT_LENGTH)

run() {
  if [ -n "${DRY_RUN:-}" ]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi
}
on_server() {  # a shell command, run in REMOTE_DIR on the server
  run ssh "$GT_HOST" "mkdir -p $(printf %q "$REMOTE_DIR") && cd $(printf %q "$REMOTE_DIR") && $1"
}
job_env() {  # KEY=value lines for the settings that are set
  for v in "${JOB_VARS[@]}"; do
    [ -n "${!v:-}" ] && printf '%s=%q\n' "$v" "${!v}"
  done
  return 0
}
results_subdir() {  # where this SET / CONTEXT keeps its results, inside results/
  local d=""
  [ -n "${SET:-}" ] && [ "$SET" != v1 ] && d="sets/$SET"
  [ -n "${CONTEXT:-}" ] && d="${d:+$d/}context-$CONTEXT"
  echo "$d"
}

sync_code() {
  # Code and data only: never results, annotation sheets, the venv, API keys or partner PDFs.
  local from
  from="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' + uncommitted changes')"
  [ -z "${DRY_RUN:-}" ] && echo "$from (synced $(date -u +%Y-%m-%dT%H:%MZ))" > SYNCED_FROM
  run ssh "$GT_HOST" "mkdir -p $(printf %q "$REMOTE_DIR")"
  run rsync -az --exclude=/.git --exclude=/.venv --exclude=/results --exclude=/annotation \
    --exclude=/remote-results --exclude=.env --exclude='.env.*' --exclude=/jobs/remote.env \
    --exclude=__pycache__ --exclude=.pytest_cache --exclude='*.pdf' --exclude=.DS_Store \
    ./ "$GT_HOST:$REMOTE_DIR/"
  [ -z "${DRY_RUN:-}" ] && rm -f SYNCED_FROM
  echo "Code synced to $GT_HOST:$REMOTE_DIR ($from)."
}

write_job_env() {
  local body
  body="$(job_env)"
  if [ -n "${DRY_RUN:-}" ]; then
    echo "+ (write jobs/job.env on the server:)"; echo "$body" | sed 's/^/    /'
  else
    printf '%s\n' "$body" | ssh "$GT_HOST" "cat > $(printf %q "$REMOTE_DIR/jobs/job.env")"
  fi
}

case "${1:-}" in
  check)
    on_server "echo \"host: \$(hostname)\";
      echo; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader \
        || echo 'WARNING: nvidia-smi failed';
      echo; echo 'GPU processes (someone else may be using a GPU):';
      nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null || true;
      echo; command -v tmux > /dev/null && echo 'tmux: ok' || echo 'WARNING: no tmux on this server';
      python3 --version;
      mkdir -p $(printf %q "$OLLAMA_MODELS") && echo 'model folder: ok' && df -h $(printf %q "$OLLAMA_MODELS") | tail -1;
      ${VENV:+test -w \$(dirname $(printf %q "$VENV")) && echo 'venv folder: ok' || echo 'WARNING: cannot write $(dirname "$VENV")';}
      curl -sfI https://ollama.com > /dev/null && echo 'internet: ok' \
        || echo 'WARNING: no internet; setup cannot download Ollama or models'"
    ;;
  sync)
    sync_code
    ;;
  setup)
    sync_code
    write_job_env
    on_server "set -a; . jobs/job.env; set +a; bash jobs/setup.sh"
    ;;
  launch)
    sync_code
    write_job_env
    # Start in tmux: survives a dropped SSH connection or a rebooted jump host.
    on_server "if tmux has-session -t $SESSION 2>/dev/null; then
        echo 'A job is already running in tmux session $SESSION: use status, attach or stop.'; exit 1; fi
      mkdir -p results/jobs
      tmux new-session -d -s $SESSION 'set -a; . jobs/job.env; set +a; bash jobs/run.sh 2>&1 | tee results/jobs/latest.log'
      echo 'Started in tmux session $SESSION. Follow it with: bash jobs/remote.sh status (or attach).'"
    ;;
  status)
    on_server "if tmux has-session -t $SESSION 2>/dev/null; then echo 'RUNNING (tmux session $SESSION)';
        else echo 'NOT RUNNING (finished, stopped or never started)'; fi
      echo; tail -n ${LINES_SHOWN:-25} results/jobs/latest.log 2>/dev/null || echo '(no log yet)'
      echo; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true"
    ;;
  attach)
    run ssh -t "$GT_HOST" "tmux attach -t $SESSION"
    ;;
  stop)
    on_server "tmux kill-session -t $SESSION && echo 'Stopped. Saved work is kept; launch again to carry on.'"
    ;;
  fetch)
    dest="remote-results/${GT_HOST}-$(date -u +%Y%m%dT%H%M%SZ)"
    run mkdir -p "$dest"
    run rsync -az "$GT_HOST:$REMOTE_DIR/results/" "$dest/"
    sub="$(results_subdir)"
    merge_args=(-m pipeline)
    [ -n "${SET:-}" ] && merge_args+=(--set "$SET")
    [ -n "${CONTEXT:-}" ] && merge_args+=(--context "$CONTEXT")
    run .venv/bin/python "${merge_args[@]}" merge "$dest${sub:+/$sub}"
    # Rebuild every table and the report from the merged files (no model calls).
    for step in analyze "pressure analyze" "mitigate analyze" report; do
      # shellcheck disable=SC2086
      run .venv/bin/python "${merge_args[@]}" $step > "$dest/rebuild-${step// /-}.log" 2>&1 \
        || echo "($step did not finish; see $dest/rebuild-${step// /-}.log)"
    done
    out="results${sub:+/$sub}"
    echo
    echo "Fetched into $dest (job log: $dest/jobs/latest.log)."
    echo "Report:    $out/private/report.html   (private systems; $out/report.html if none)"
    echo "Tables:    $out/tables/"
    echo "Summaries: $out/private/harness/<system>/<latest>.md"
    ;;
  send-env)
    echo "This copies .env, with your API keys, to $GT_HOST (a shared machine), readable by you only."
    echo "Only do it if the partner agreement allows running their API from the university server."
    if [ -z "${DRY_RUN:-}" ]; then
      read -r -p "Continue? [y/N] " ok
      [ "$ok" = y ] || [ "$ok" = Y ] || { echo "Not copied."; exit 1; }
    fi
    run scp .env "$GT_HOST:$REMOTE_DIR/.env"
    on_server "chmod 600 .env && echo '.env copied (mode 600).'"
    ;;
  *)
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
