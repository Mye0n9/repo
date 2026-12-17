# Common paths for local (Slurm / RTX 3090) testing. Source this file; do not execute it.
# Override any variable by exporting it before sourcing.

AISC_REPO="${AISC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Official challenge repo (client/bench.py, client/sample_workloads.py). Kept untouched.
AISC_CLIENT_DIR="${AISC_CLIENT_DIR:-$AISC_REPO/docs/2627/client}"

# Large files live on shared storage, not in the repo.
AISC_DATA="${AISC_DATA:-/shared/s3/lab07/$USER/aisc}"
AISC_MODEL_DIR="${AISC_MODEL_DIR:-$AISC_DATA/models/Qwen3.5-9B}"   # mounted as /model in the eval
AISC_RESULTS="${AISC_RESULTS:-$AISC_REPO/results}"

# Pinned versions (match the recommended base image vllm/vllm-openai:v0.34.0).
AISC_VLLM_VERSION="${AISC_VLLM_VERSION:-0.34.0}"
AISC_MODEL_REPO="${AISC_MODEL_REPO:-Qwen/Qwen3.5-9B}"

# Server and client conda envs (separate because the client pins transformers).
AISC_CONDA="${AISC_CONDA:-$HOME/anaconda3}"
AISC_SERVER_ENV="${AISC_SERVER_ENV:-$AISC_CONDA/envs/aisc-server}"
AISC_CLIENT_VENV="${AISC_CLIENT_VENV:-$AISC_CONDA/envs/aisc-client}"
# One-file copy of the server env, unpacked to node-local disk by run_local_eval.sh.
AISC_ENV_TAR="${AISC_ENV_TAR:-$AISC_DATA/aisc-server-env.tar.zst}"

# Submission image (registered name). Used only by scripts/submit.sh.
AISC_IMAGE="${AISC_IMAGE:-ghcr.io/mye0n9/my-server}"

export AISC_REPO AISC_CLIENT_DIR AISC_DATA AISC_MODEL_DIR AISC_RESULTS AISC_VLLM_VERSION \
       AISC_MODEL_REPO AISC_CONDA AISC_SERVER_ENV AISC_CLIENT_VENV AISC_IMAGE
