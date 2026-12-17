#!/usr/bin/env bash
# AISC 26/27 serving entrypoint. The same script runs:
#   - inside the submission image (eval server: A100 40GB, 24GiB cap, /model read-only)
#   - natively on Slurm RTX 3090 nodes via scripts/run_local_eval.sh
#
# Contract: 0.0.0.0:$PORT, GET /v1/models, POST /v1/completions (SSE), model name $SERVED_MODEL_NAME.
#
# Tunables (env, all optional; defaults = baseline-safe vLLM config):
#   AISC_GPU_MEM_LIMIT_GIB   hard cap from the rules                         (default 24)
#   AISC_GPU_MEM_MARGIN_GIB  headroom kept below the cap for CUDA context,
#                            allocator fragmentation, etc.                     (default 1.5)
#   AISC_MAX_MODEL_LEN       --max-model-len                                   (default 262144)
#   AISC_KV_CACHE_DTYPE      --kv-cache-dtype (auto = BF16 = baseline)         (default auto)
#   AISC_MAX_NUM_SEQS        --max-num-seqs                                    (default: vLLM default)
#   AISC_MAX_BATCHED_TOKENS  --max-num-batched-tokens (chunked prefill size)    (default: vLLM default)
#   AISC_PREFIX_CACHING      1 / 0 / "" (=vLLM default)                        (default "")
#   AISC_EXTRA_ARGS          extra raw args appended to `vllm serve`
#   AISC_DRY_RUN=1           print the command and exit
#
# A config profile (configs/*.env, plain KEY=VALUE lines) is loaded from $AISC_CONFIG, or from
# config.env next to this script (baked into the image by server/Dockerfile).
set -euo pipefail

AISC_CONFIG="${AISC_CONFIG:-$(dirname "$(readlink -f "$0")")/config.env}"
if [[ -f "$AISC_CONFIG" ]]; then
  echo "[entrypoint] config: $AISC_CONFIG" >&2
  set -a; source "$AISC_CONFIG"; set +a
fi

MODEL_PATH="${MODEL_PATH:-/model}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-submission}"
PORT="${PORT:-8000}"

LIMIT_GIB="${AISC_GPU_MEM_LIMIT_GIB:-24}"
MARGIN_GIB="${AISC_GPU_MEM_MARGIN_GIB:-1.5}"

# vLLM's --gpu-memory-utilization is a fraction of the *total* device memory, and vLLM refuses
# to start if that much is not free. Budget = min(cap, free now) - margin, expressed vs total.
GPU_UTIL=$(python3 - "$LIMIT_GIB" "$MARGIN_GIB" <<'EOF'
import sys, torch
limit, margin = float(sys.argv[1]) * 2**30, float(sys.argv[2]) * 2**30
free, total = torch.cuda.mem_get_info()
budget = min(limit, free) - margin
util = budget / total
print(f"[entrypoint] gpu total={total/2**30:.2f}GiB free={free/2**30:.2f}GiB cap={limit/2**30:.2f}GiB "
      f"margin={margin/2**30:.2f}GiB -> budget={budget/2**30:.2f}GiB util={util:.4f}", file=sys.stderr)
if util <= 0.3:
    sys.exit(f"[entrypoint] GPU budget too small ({budget/2**30:.2f}GiB)")
print(f"{util:.4f}")
EOF
)

args=(
  serve "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0 --port "$PORT"
  --dtype bfloat16                                  # weights stay BF16 (rule)
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "${AISC_MAX_MODEL_LEN:-262144}"
  --kv-cache-dtype "${AISC_KV_CACHE_DTYPE:-auto}"
  --limit-mm-per-prompt '{"image":0,"video":0}'     # text-only workload: skip vision encoder
  --disable-log-requests
)
[[ -n "${AISC_MAX_NUM_SEQS:-}" ]]       && args+=(--max-num-seqs "$AISC_MAX_NUM_SEQS")
[[ -n "${AISC_MAX_BATCHED_TOKENS:-}" ]] && args+=(--max-num-batched-tokens "$AISC_MAX_BATCHED_TOKENS")
case "${AISC_PREFIX_CACHING:-}" in
  1) args+=(--enable-prefix-caching) ;;
  0) args+=(--no-enable-prefix-caching) ;;
esac
# shellcheck disable=SC2206  # intentional word splitting of user-supplied extra args
[[ -n "${AISC_EXTRA_ARGS:-}" ]] && args+=(${AISC_EXTRA_ARGS})

echo "[entrypoint] vllm ${args[*]}" >&2
[[ "${AISC_DRY_RUN:-0}" == 1 ]] && exit 0
exec vllm "${args[@]}"
