#!/usr/bin/env bash
# One H100 session, unattended: installs the engines, runs every planned measurement in order of value, and packs the
# results after each step. Nothing here rents or stops a pod: it bills until you stop it.
#
#   bash scripts/h100_session.sh             on a RunPod H100 (start it inside tmux, so a lost connection cannot end it)
#   bash scripts/h100_session.sh --dry-run   on a free Kaggle T4: the same path with small T4 experiments
#   bash scripts/h100_session.sh --list      the steps with their time estimates and limits
#
# Run it again to continue: finished steps are skipped (delete results/session/<mode>/<step>.done to repeat one).
#
# Settings (environment variables):
#   BUDGET_USD=15 PRICE_USD_PER_HOUR=4.39   no step starts, or keeps running, past this much pod time
#   MAX_MINUTES                             the same limit in minutes; overrides the two above (dry run: 120)
#   STEPS="poisson-fp8 gate"                run only these steps
#   OUT                                     where the archive goes (default: /workspace, /kaggle/working or $HOME)
#   VENVS=/tmp/infer-lab-venvs              one virtual environment per engine
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

MODE=h100
LIST=
for arg in "$@"; do
  case $arg in
    --dry-run) MODE=dry-run ;;
    --list) LIST=1 ;;
    *) sed -n '2,18p' "$0"; exit 2 ;;
  esac
done

BUDGET_USD=${BUDGET_USD:-15}
PRICE_USD_PER_HOUR=${PRICE_USD_PER_HOUR:-4.39}
STEPS=${STEPS:-}
export VENVS=${VENVS:-/tmp/infer-lab-venvs}
CFG=configs/experiments
STATE=results/session/$MODE
RESERVE_MIN=3 # kept back at the end for packing the results
if [ "$MODE" = h100 ]; then
  export RESULTS=results
  MAX_MINUTES=${MAX_MINUTES:-$(awk "BEGIN { print int($BUDGET_USD / $PRICE_USD_PER_HOUR * 60) }")}
else
  export RESULTS=results/smoke/dry-run # gitignored: a dry run is a plumbing check, not a result
  MAX_MINUTES=${MAX_MINUTES:-120}
fi

# ---------------------------------------------------------------- what the steps run (each in its own bash, exported)

venv_for() { # venv_for <engine>: use that engine's environment; server.py finds `vllm` and `trtllm-serve` on PATH
  export PATH="$VENVS/$1/bin:$PATH"
}

make_venv() { # make_venv <engine>
  command -v uv >/dev/null || PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -q uv
  [ -x "$VENVS/$1/bin/python" ] || uv venv -q --python 3.12 "$VENVS/$1"
}

lock() { # lock <engine> <package==version it must contain>: a lock file is evidence only if it names the engine (F9)
  local file=env/lock-$MODE-$1.txt
  uv pip freeze -q --python "$VENVS/$1/bin/python" --exclude-editable >"$file"
  grep -qiE "^${2}([+]|$)" "$file" || { echo "$file does not contain $2"; return 1; }
}

setup_vllm() {
  make_venv vllm
  uv pip install -q --python "$VENVS/vllm/bin/python" -r requirements-kaggle.txt -e .
  lock vllm "$(grep -oE '^vllm==[0-9.]+' requirements-kaggle.txt)"
  venv_for vllm
  python -m infer_lab.env_info
}

setup_trtllm() {
  local cu130=https://download.pytorch.org/whl/cu130 sudo=
  [ "$(id -u)" = 0 ] || sudo=sudo
  $sudo apt-get update -qq
  $sudo apt-get install -y -qq libopenmpi-dev >/dev/null
  make_venv trtllm
  # From this index, or pip's torch 2.9.1 for CUDA 12.8 would replace the CUDA 13 build that TRT-LLM needs.
  uv pip install -q --python "$VENVS/trtllm/bin/python" --extra-index-url "$cu130" --index-strategy unsafe-best-match \
    "torch==2.9.1+cu130" "tensorrt_llm==1.2.1" "pyarrow<20" -e .
  lock trtllm "tensorrt[-_]llm==1.2.1"
  venv_for trtllm
  python -c 'import tensorrt_llm, torch; print("tensorrt_llm", tensorrt_llm.__version__, "torch", torch.__version__)'
}

download() { # download <model>...: everything the later steps read, so none of them waits for the network
  venv_for vllm
  python - "$@" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
from infer_lab.datasets import SHAREGPT_FILE, SHAREGPT_REPO
hf_hub_download(SHAREGPT_REPO, SHAREGPT_FILE, repo_type="dataset")
for model in sys.argv[1:]:
    print(model, snapshot_download(model), flush=True)
PY
}

bench() { # bench <engine> <config> [--smoke]
  venv_for "$1"
  python -m infer_lab.runner --exp "$2" --results "$RESULTS" "${@:3}"
}

accuracy() { # accuracy <config> [--limit N]
  venv_for vllm
  python -m infer_lab.accuracy --exp "$1" --results "$RESULTS" "${@:2}"
}

gate() { # gate [--limit N]
  venv_for vllm
  python -m infer_lab.accuracy --report --results "$RESULTS" "$@"
}

power_limit() { # is a power-cap sweep possible on this machine? Containers are usually refused
  local before
  before=$(nvidia-smi -i 0 --query-gpu=power.limit --format=csv,noheader,nounits)
  nvidia-smi -i 0 --query-gpu=power.limit,power.min_limit,power.max_limit --format=csv
  if nvidia-smi -i 0 -pl "$(awk "BEGIN { print int($before - 10) }")"; then
    nvidia-smi -i 0 -pl "${before%.*}"
    echo "power limit: CAN be changed here (restored to $before W)"
  else
    echo "power limit: cannot be changed here"
  fi
}

export MODE
export -f venv_for make_venv lock setup_vllm setup_trtllm download bench accuracy gate power_limit

# ------------------------------------------------------------------------------------------------ the session's plan

plan() { # step <name> <estimate, min> <limit, min> <command>; `need` marks a step the rest depends on
  local fp8=$CFG/h100_qwen3-8b_vllm_fp8 bf16=$CFG/h100_qwen3-8b_vllm_bf16
  if [ "$MODE" = h100 ]; then
    need setup-vllm 6 20 "setup_vllm"
    need download 6 25 "download nvidia/Qwen3-8B-FP8 Qwen/Qwen3-8B Qwen/Qwen3-Embedding-0.6B"
    need smoke 5 20 "bench vllm ${fp8}_poisson.yaml --smoke"
    step accuracy-bf16 6 20 "accuracy $bf16.yaml"
    step accuracy-fp8 6 20 "accuracy $fp8.yaml"
    step accuracy-bf16-again 6 20 "accuracy $bf16.yaml" # the second reference run measures the noise (D-017)
    step gate 1 3 "gate"
    step poisson-fp8 18 40 "bench vllm ${fp8}_poisson.yaml"
    step poisson-bf16 18 40 "bench vllm ${bf16}_poisson.yaml"
    step batch-fp8 8 20 "bench vllm ${fp8}_batch.yaml"
    step embeddings 6 20 "bench vllm $CFG/h100_qwen3-embedding-0.6b_bf16.yaml"
    step power-limit 1 2 "power_limit"
    step setup-trtllm 10 25 "setup_trtllm"
    step trtllm-graphs 12 25 "bench trtllm $CFG/h100_qwen3-8b_trtllm_fp8_graphs.yaml"
  else
    need setup-vllm 6 25 "setup_vllm"
    need download 4 25 "download Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-3B-Instruct-AWQ Qwen/Qwen3-Embedding-0.6B"
    need smoke 4 20 "bench vllm $CFG/t4_qwen3b_fp16_poisson_split.yaml --smoke"
    step time-limit 2 2 "bench vllm $CFG/t4_qwen3b_fp16_poisson_split.yaml" # must end as TIMEOUT and free the GPU
    step accuracy-fp16 4 15 "accuracy $CFG/t4_qwen3b_fp16.yaml --limit 16"
    step accuracy-awq 4 15 "accuracy $CFG/t4_qwen3b_awq.yaml --limit 16"
    step gate 1 3 "gate --limit 16"
    step poisson-split 20 40 "bench vllm $CFG/t4_qwen3b_fp16_poisson_split.yaml" # compare with F11 at 1 request/s
    step batch 4 15 "bench vllm $CFG/t4_qwen3b_fp16_batch.yaml --smoke"
    step embeddings 4 15 "bench vllm $CFG/t4_qwen3-embedding-0.6b_fp16.yaml --smoke"
    step power-limit 1 2 "power_limit"
    step setup-trtllm 10 25 "setup_trtllm" # install only: the T4 is not supported by this TRT-LLM version
  fi
}

# --------------------------------------------------------------------------------------------------------- machinery

elapsed_min() { echo $((($(date +%s) - STARTED) / 60)); }
left_min() { echo $((MAX_MINUTES - RESERVE_MIN - $(elapsed_min))); }
cost() { awk "BEGIN { printf \"%.2f\", $(elapsed_min) / 60 * $PRICE_USD_PER_HOUR }"; }
say() { echo "[$(date +%H:%M:%S), minute $(elapsed_min) of $MAX_MINUTES] $*" | tee -a "$STATE/session.log"; }
record() { printf '%-20s %-9s %4s min\n' "$1" "$2" "$3" >>"$STATE/summary.txt"; }

gpu_used_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1; }

stop_servers() { # a step that was cut off can leave its server on the GPU, where it would spoil the next step
  local pattern='vllm serve|VLLM::|trtllm-serve|mpi4py.futures.server' _
  pkill -TERM -f "$pattern" && sleep 10
  pkill -KILL -f "$pattern"
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
    [ "$(gpu_used_mb)" -lt 1500 ] && return 0
    sleep 5
  done
  say "WARNING: $(gpu_used_mb) MB still in use on the GPU"
}

save_results() { # everything written since the session began, replaced in one move so the archive is never half-written
  find results env -type f -newer "$STATE/started" -print0 2>/dev/null |
    tar --null -czf "$ARCHIVE.part" -T - && mv "$ARCHIVE.part" "$ARCHIVE"
}

CHILD=
interrupted() {
  trap - INT TERM
  say "interrupted; stopping"
  if [ -n "$CHILD" ]; then
    kill -TERM "$CHILD" 2>/dev/null
    wait "$CHILD"
    stop_servers
  fi
  finish
  exit 130
}

step() {
  local name=$1 estimate=$2 limit=$3 command=$4 left rc status began
  if [ -n "$LIST" ]; then
    printf '%-20s ~%2s min, at most %2s   %s\n' "$name" "$estimate" "$limit" "$command"
    TOTAL=$((TOTAL + estimate))
    return 0
  fi
  if [ -n "$STEPS" ] && [[ " $STEPS " != *" $name "* ]]; then return 0; fi
  if [ -e "$STATE/$name.done" ]; then
    say "$name: already done"
    return 0
  fi
  left=$(left_min)
  if [ "$estimate" -gt "$left" ]; then
    say "$name: SKIPPED, needs about $estimate min and $left are left"
    record "$name" SKIPPED 0
    FAILED=$((FAILED + 1))
    return 1
  fi
  [ "$limit" -le "$left" ] || limit=$left

  say "$name: started, at most $limit min (about USD $(cost) so far)"
  began=$(date +%s)
  # In the background with `wait`, so Ctrl-C reaches interrupted() at once. `timeout` signals the whole process group;
  # server.py turns SIGTERM into a clean stop of its servers, and the KILL is for a process that ignores it.
  timeout --kill-after=120 "${limit}m" bash -euo pipefail -c "$command" > >(tee "$STATE/$name.log") 2>&1 &
  CHILD=$!
  wait "$CHILD"
  rc=$?
  CHILD=
  case $rc in
    0) status=ok && touch "$STATE/$name.done" ;;
    124 | 137) status=TIMEOUT ;;
    *) status=FAILED ;;
  esac
  [ $rc = 0 ] || FAILED=$((FAILED + 1))
  record "$name" "$status" $((($(date +%s) - began + 30) / 60))
  say "$name: $status (exit code $rc)"
  stop_servers
  save_results || say "WARNING: could not write $ARCHIVE"
  return $rc
}

need() {
  step "$@" && return 0
  say "$1 is needed by every later step; stopping here"
  finish
  exit 1
}

finish() {
  save_results || say "WARNING: could not write $ARCHIVE"
  echo
  cat "$STATE/summary.txt"
  say "finished"
  ls -lh "$ARCHIVE"
  if [ "$MODE" = h100 ]; then
    echo
    echo "THE POD IS STILL BILLING: about USD $(cost) so far at $PRICE_USD_PER_HOUR/h."
    echo "1. Copy $ARCHIVE to your own machine and check that it opens (tar -tzf)."
    echo "2. Then terminate the pod in the RunPod console."
  fi
}

preflight() {
  local gpu free_gb dir
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) || { echo "no NVIDIA GPU here"; exit 1; }
  if [ "$MODE" = h100 ] && [[ $gpu != *H100* ]]; then
    echo "expected an H100, found: $gpu (use --dry-run elsewhere)"
    exit 1
  fi
  if [ "$(gpu_used_mb)" -ge 1500 ]; then
    echo "the GPU is already in use ($(gpu_used_mb) MB); stop that first"
    exit 1
  fi
  mkdir -p "$VENVS" "${HF_HOME:-$HOME/.cache/huggingface}" env
  for dir in "$VENVS" "${HF_HOME:-$HOME/.cache/huggingface}"; do
    free_gb=$(df -Pk "$dir" | awk 'NR == 2 { print int($4 / 1e6) }')
    if [ "$free_gb" -lt "$1" ]; then
      echo "only $free_gb GB free at $dir; $1 GB are needed"
      exit 1
    fi
  done
  ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" # a batch job holds 2,048 connections open
  git diff --quiet HEAD -- . ':!results' ':!env' || say "WARNING: uncommitted changes; runs will be marked -dirty"
  say "$gpu, $(git log --oneline -1)"
}

FAILED=0
if [ -n "$LIST" ]; then
  TOTAL=0
  plan
  echo "about $TOTAL min in total; the limit is $MAX_MINUTES min of pod time"
  exit 0
fi

mkdir -p "$STATE" "$RESULTS"
if [ -f "$STATE/pid" ] && kill -0 "$(cat "$STATE/pid")" 2>/dev/null; then
  echo "already running as process $(cat "$STATE/pid")"
  exit 1
fi
echo $$ >"$STATE/pid"
if [ ! -f "$STATE/started" ]; then # on a pod the clock starts with the container, because billing did
  up=$(ps -o etimes= -p 1 2>/dev/null | tr -d ' ')
  [[ $up =~ ^[0-9]+$ ]] || up=0
  echo $(($(date +%s) - up)) >"$STATE/started"
fi
STARTED=$(cat "$STATE/started")
[ "$MODE" = h100 ] || STARTED=$(date +%s) # nothing is billed: every start gets the full time
# A new machine can keep the repository but not the environments and models (Kaggle, a restarted pod).
[ -d "$VENVS" ] || rm -f "$STATE"/setup-*.done "$STATE/download.done"
if [ -z "${OUT:-}" ]; then
  OUT=$HOME
  for dir in /kaggle/working /workspace; do [ -w "$dir" ] && OUT=$dir; done
fi
ARCHIVE=$OUT/infer-lab-$MODE.tar.gz

trap interrupted INT TERM
if [ "$MODE" = h100 ]; then preflight 80; else preflight 35; fi
plan
finish
[ "$FAILED" = 0 ]
