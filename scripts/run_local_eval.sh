#!/usr/bin/env bash
# Reproduce the AISC evaluation flow on one GPU. Run INSIDE a GPU allocation
# (via scripts/slurm_eval.sbatch, or `srun --gres=gpu:1 ... scripts/run_local_eval.sh ...`).
#
#   1. start the server with server/entrypoint.sh + a config profile (native vLLM env, or the
#      Docker image with --cap-drop ALL and /model read-only when --mode docker)
#   2. readiness exactly like the evaluator: GET /v1/models OK and a 1-token streamed completion,
#      within 15 minutes
#   3. sample whole-device GPU memory every 0.5 s (peak must stay <= 24GiB)
#   4. run the official client (via scripts/bench_ext.py), then scripts/judge.py if --baseline
#
# Usage:
#   scripts/run_local_eval.sh --config configs/baseline.env --name baseline-serial --serial
#   scripts/run_local_eval.sh --config configs/dev.env --name dev-r0.2 --rate 0.2 \
#       --baseline results/baseline-serial
# Options:
#   --config FILE        config profile (configs/*.env)                         [required]
#   --name NAME          results go to $AISC_RESULTS/NAME (must not exist)       [required]
#   --rate R             Poisson arrival rate (default: bench.py's 0.1)
#   --books 5,14,...     book ids (default: bench.py's 10 books). Changes the generated questions!
#   --only-books 5,14,.. official 10-book questions, filtered to these books (comparable subsets)
#   --max-requests N     only the first N requests (smoke test)
#   --serial             one request at a time (single-run reference for SLO)
#   --seed S             client seed (default: bench.py's)
#   --baseline DIR       judge against this serial baseline run
#   --mode native|docker native = conda env on this node (default); docker = submission image
#   --image IMG          image for --mode docker
#   --cold               fresh compile caches (realistic readiness time; slower)
#   --keep-server        leave the server running after the bench (prints its URL)
#   --no-stage           use the model and server env from shared NFS instead of node-local copies
set -euo pipefail
source "$(dirname "$0")/env.sh"

CONFIG= NAME= RATE= BOOKS= ONLYBOOKS= MAXREQ= SERIAL= SEED= BASELINE= MODE=native IMAGE= COLD= KEEP= NOSTAGE=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --books) BOOKS="$2"; shift 2 ;;
    --only-books) ONLYBOOKS="$2"; shift 2 ;;
    --max-requests) MAXREQ="$2"; shift 2 ;;
    --serial) SERIAL=1; shift ;;
    --seed) SEED="$2"; shift 2 ;;
    --baseline) BASELINE="${BASELINE:+$BASELINE }$2"; shift 2 ;;   # repeatable: refs are merged
    --mode) MODE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --cold) COLD=1; shift ;;
    --keep-server) KEEP=1; shift ;;
    --no-stage) NOSTAGE=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$CONFIG" && -n "$NAME" ]] || { echo "--config and --name are required" >&2; exit 2; }
CONFIG="$(readlink -f "$CONFIG")"
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG" >&2; exit 2; }
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || { echo "no GPU allocated (CUDA_VISIBLE_DEVICES empty): run under Slurm" >&2; exit 2; }
"$AISC_SERVER_ENV/bin/python" -c "import torch; torch.zeros(1, device='cuda')" >/dev/null 2>&1 \
  || { echo "GPU unusable on $(hostname) (CUDA init failed): bad node, resubmit with --exclude=$(hostname)" >&2; exit 3; }
[[ -f "$AISC_MODEL_DIR/config.json" ]] || { echo "model missing: $AISC_MODEL_DIR (scripts/setup_env.sh assets)" >&2; exit 2; }

OUT="$AISC_RESULTS/$NAME"
[[ ! -e "$OUT" ]] || { echo "results dir exists: $OUT (pick another --name)" >&2; exit 2; }
mkdir -p "$OUT"
cp "$CONFIG" "$OUT/config.env"

PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
BASE_URL="http://127.0.0.1:$PORT"
GPU_IDX="${CUDA_VISIBLE_DEVICES%%,*}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CACHE_ROOT="/tmp/$USER/aisc-cache"; [[ -n "$COLD" ]] && CACHE_ROOT="/tmp/$USER/aisc-cache-cold-$$"
mkdir -p "$CACHE_ROOT"

log() { echo "[run_local_eval $(date +%T)] $*" | tee -a "$OUT/run.log" >&2; }

# ---- model: node-local, read-only copy (NFS load took ~3 min; eval mounts /model read-only) ----
MODEL_DIR="$AISC_MODEL_DIR"
if [[ -z "$NOSTAGE" ]]; then
  MODEL_DIR="/tmp/$USER/aisc-model/$(basename "$AISC_MODEL_DIR")"
  (
    flock 9
    if [[ ! -f "$MODEL_DIR/.complete" ]]; then
      log "staging model to node-local $MODEL_DIR"
      rm -rf "$MODEL_DIR"; mkdir -p "$MODEL_DIR"
      cp -L "$AISC_MODEL_DIR"/* "$MODEL_DIR"/
      chmod a-w "$MODEL_DIR"/*
      touch "$MODEL_DIR/.complete"
    fi
  ) 9>"/tmp/$USER/aisc-model.lock"
fi

# ---- server env: node-local copy. Importing vllm/torch from the NFS conda env took 1-9 min
# (varies with NFS load) and once pushed startup past 15 min; the eval image has it on local disk.
# Copying the env's ~113k files over NFS took >24 min, so it is unpacked from one tarball
# made by `scripts/setup_env.sh pack`.
SERVER_ENV="$AISC_SERVER_ENV"
if [[ -z "$NOSTAGE" ]]; then
  SERVER_ENV="/tmp/$USER/aisc-env/$(basename "$AISC_SERVER_ENV")"
  [[ -f "$AISC_ENV_TAR" ]] || { echo "missing $AISC_ENV_TAR: run scripts/setup_env.sh pack" >&2; exit 2; }
  [[ "$AISC_ENV_TAR" -nt "$AISC_SERVER_ENV/conda-meta/history" ]] \
    || { echo "$AISC_ENV_TAR is older than the server env: run scripts/setup_env.sh pack" >&2; exit 2; }
  STAMP="$(stat -c %Y-%s "$AISC_ENV_TAR")"
  (
    flock 9
    if [[ "$(cat "$SERVER_ENV/.complete" 2>/dev/null)" != "$STAMP" ]]; then
      log "unpacking server env to node-local $SERVER_ENV"
      rm -rf "$SERVER_ENV"; mkdir -p "$SERVER_ENV"
      zstd -dc -q "$AISC_ENV_TAR" | tar -C "$SERVER_ENV" --no-same-owner -xf -
      # Console scripts carry the original prefix in their shebang; point them at the copy.
      grep -rlI --null "^#!$AISC_SERVER_ENV/bin/" "$SERVER_ENV/bin" 2>/dev/null \
        | xargs -0 -r sed -i "1s|^#!$AISC_SERVER_ENV/bin/|#!$SERVER_ENV/bin/|"
      echo "$STAMP" > "$SERVER_ENV/.complete"
      log "server env ready"
    fi
  ) 9>"/tmp/$USER/aisc-env.lock"
fi

SERVER_PID= MON_PID= CONTAINER=
cleanup() {
  [[ -n "$MON_PID" ]] && kill "$MON_PID" 2>/dev/null || true
  if [[ -z "$KEEP" ]]; then
    [[ -n "$SERVER_PID" ]] && { kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true; }
    [[ -n "$CONTAINER" ]] && docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    sleep 3
    [[ -n "$SERVER_PID" ]] && { kill -KILL -- "-$SERVER_PID" 2>/dev/null || true; }
  fi
  [[ -n "$COLD" ]] && rm -rf "$CACHE_ROOT" || true
}
trap cleanup EXIT

# ---- GPU memory monitor (whole device; includes CUDA contexts and everything else) ----
nvidia-smi -i "$GPU_IDX" --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"
log "gpu: $(cat "$OUT/gpu.txt") (index $GPU_IDX) host=$(hostname) port=$PORT mode=$MODE"
nvidia-smi -i "$GPU_IDX" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 500 \
  > "$OUT/gpu_mem.csv" 2>/dev/null &
MON_PID=$!

# ---- start the server ----
T0=$(date +%s.%N)
if [[ "$MODE" == native ]]; then
  # Same env the image sets; offline like the eval network. CUDA_HOME: the pip CUDA 13.0 toolkit
  # inside the env (setup_env.sh server), for FlashInfer's JIT kernels (nodes have no system nvcc).
  setsid env \
    PATH="$SERVER_ENV/bin:$PATH" \
    CUDA_HOME="$SERVER_ENV/cuda-home" \
    AISC_CONFIG="$CONFIG" MODEL_PATH="$MODEL_DIR" SERVED_MODEL_NAME=submission PORT="$PORT" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TRITON_CACHE_DIR="$CACHE_ROOT/triton" \
    TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor" XDG_CACHE_HOME="$CACHE_ROOT/xdg" \
    bash "$AISC_REPO/server/entrypoint.sh" > "$OUT/server.log" 2>&1 &
  SERVER_PID=$!
elif [[ "$MODE" == docker ]]; then
  [[ -n "$IMAGE" ]] || { echo "--image required for --mode docker" >&2; exit 2; }
  command -v docker >/dev/null || { echo "docker not available on $(hostname)" >&2; exit 2; }
  CONTAINER="aisc-$NAME-$$"
  # Mirrors the eval: one GPU, no capabilities, model read-only at /model, only the client port.
  docker run -d --name "$CONTAINER" --gpus "\"device=$GPU_IDX\"" --cap-drop ALL \
    --shm-size 16g -v "$MODEL_DIR:/model:ro" -v "$CONFIG:/opt/submission/config.env:ro" \
    -e PORT=8000 -p "127.0.0.1:$PORT:8000" "$IMAGE" > "$OUT/container.id"
  docker logs -f "$CONTAINER" > "$OUT/server.log" 2>&1 &
else
  echo "bad --mode: $MODE" >&2; exit 2
fi
log "server starting (config $(basename "$CONFIG")); log: $OUT/server.log"

# ---- readiness: /v1/models + 1-token generation, 15 min limit ----
alive() { if [[ -n "$SERVER_PID" ]]; then kill -0 "$SERVER_PID" 2>/dev/null; else [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" == true ]]; fi; }
READY_S=
DEADLINE=$(( $(date +%s) + 900 ))
while (( $(date +%s) < DEADLINE )); do
  alive || { log "server exited during startup; tail of server.log:"; tail -30 "$OUT/server.log" >&2; exit 1; }
  if curl -sf -m 5 "$BASE_URL/v1/models" 2>/dev/null | grep -q '"submission"' &&
     curl -sfN -m 60 "$BASE_URL/v1/completions" -H 'Content-Type: application/json' \
       -d '{"model":"submission","prompt":"Hello","max_tokens":1,"temperature":0,"stream":true}' 2>/dev/null \
       | grep -q '"text"'; then
    READY_S=$(python3 -c "import time; print(round(time.time() - $T0, 1))")
    break
  fi
  sleep 2
done
if [[ -z "$READY_S" ]]; then log "NOT READY within 15 min"; tail -30 "$OUT/server.log" >&2; exit 1; fi
log "ready in ${READY_S}s ($( [[ -n "$COLD" ]] && echo cold || echo warm ) caches)"
grep -E '\[entrypoint\]|KV cache|Maximum concurrency|GPU KV cache size|model weights took|Available KV' "$OUT/server.log" \
  | sed 's/^/  /' | tee -a "$OUT/run.log" >&2 || true

# ---- bench ----
bench_args=(--base-url "$BASE_URL" --tokenizer "$MODEL_DIR" --out "$OUT")
[[ -n "$RATE" ]] && bench_args+=(--rate "$RATE")
[[ -n "$BOOKS" ]] && bench_args+=(--books "$BOOKS")
[[ -n "$ONLYBOOKS" ]] && bench_args+=(--only-books "$ONLYBOOKS")
[[ -n "$MAXREQ" ]] && bench_args+=(--max-requests "$MAXREQ")
[[ -n "$SERIAL" ]] && bench_args+=(--serial)
[[ -n "$SEED" ]] && bench_args+=(--seed "$SEED")
log "bench: ${bench_args[*]}"
BENCH_RC=0
HF_HUB_OFFLINE=1 AISC_CLIENT_DIR="$AISC_CLIENT_DIR" \
  "$AISC_CLIENT_VENV/bin/python" "$AISC_REPO/scripts/bench_ext.py" "${bench_args[@]}" 2>&1 | tee "$OUT/bench.log" \
  || BENCH_RC=$?

# ---- record peak GPU memory and metadata ----
kill "$MON_PID" 2>/dev/null || true; MON_PID=
python3 - "$OUT" "$READY_S" "$MODE" "$CONFIG" "$(git -C "$AISC_REPO" rev-parse --short HEAD 2>/dev/null || echo none)" \
  "${RATE:-default}" "${SERIAL:-0}" "$COLD" <<'EOF'
import json, sys
out, ready, mode, config, commit, rate, serial, cold = sys.argv[1:]
used = []
for line in open(f"{out}/gpu_mem.csv"):
    try: used.append(int(line.rsplit(",", 1)[1]))
    except (ValueError, IndexError): pass
json.dump({"gpu_mem_peak_mib": max(used, default=None), "gpu_mem_samples": len(used)},
          open(f"{out}/gpu_mem.json", "w"), indent=2)
json.dump({"ready_s": float(ready), "mode": mode, "config": config, "git_commit": commit,
           "rate": rate, "serial": serial == "1", "cold_cache": cold == "1",
           "gpu": open(f"{out}/gpu.txt").read().strip()}, open(f"{out}/meta.json", "w"), indent=2)
print(f"[run_local_eval] GPU memory peak: {max(used, default=0) / 1024:.2f} GiB over {len(used)} samples")
EOF

if [[ -n "$KEEP" ]]; then log "server left running at $BASE_URL (pid ${SERVER_PID:-$CONTAINER})"; fi
[[ $BENCH_RC -eq 0 ]] || { log "bench failed (rc=$BENCH_RC)"; exit "$BENCH_RC"; }

if [[ -n "$BASELINE" ]]; then
  # shellcheck disable=SC2086  # BASELINE is a space-separated list of run dirs
  "$AISC_CLIENT_VENV/bin/python" "$AISC_REPO/scripts/judge.py" --run "$OUT" --baseline $BASELINE \
    | tee "$OUT/judge.log" || true
fi
log "done -> $OUT"
