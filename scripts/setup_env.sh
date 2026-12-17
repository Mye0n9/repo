#!/usr/bin/env bash
# One-time setup on the login node (needs internet):
#   1) conda env with vLLM (server side, same version as the recommended base image)
#   2) venv with the official client requirements
#   3) model weights -> $AISC_MODEL_DIR, InfiniteBench data -> HF cache
#   4) pack: server env -> one tarball ($AISC_ENV_TAR) for fast node-local staging
# Usage: scripts/setup_env.sh [server|client|assets|pack|all]   (default: all)
set -euo pipefail
source "$(dirname "$0")/env.sh"
what="${1:-all}"

setup_server() {
  if [[ ! -x "$AISC_SERVER_ENV/bin/python" ]]; then
    "$AISC_CONDA/bin/conda" create -y -p "$AISC_SERVER_ENV" python=3.12
  fi
  "$AISC_SERVER_ENV/bin/pip" install --upgrade pip
  "$AISC_SERVER_ENV/bin/pip" install "vllm==$AISC_VLLM_VERSION"
  # FlashInfer JIT-compiles kernels (sampler, FP8-KV attention) and the nodes have no system CUDA.
  # pip pulls nvcc/nvvm 13.5, but torch cu130's runtime headers are 13.0 and the 580 driver accepts
  # PTX up to CUDA 13.0, so pin the compiler to 13.0 ...
  "$AISC_SERVER_ENV/bin/pip" install "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" "nvidia-nvvm==13.0.88"
  # ... and give it a CUDA_HOME layout (lib64/libcudart.so). Relative links survive node-local staging.
  local h="$AISC_SERVER_ENV/cuda-home" r=../lib/python3.12/site-packages/nvidia/cu13
  rm -rf "$h"; mkdir -p "$h/lib64"
  for d in bin include nvvm; do ln -s "$r/$d" "$h/$d"; done
  ln -s "../$r/lib/libcudart.so.13" "$h/lib64/libcudart.so"
  "$AISC_SERVER_ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
}

setup_pack() {
  # Rerun after any change to the server env; run_local_eval.sh refuses a stale tarball.
  tar -C "$AISC_SERVER_ENV" -cf - . | zstd -T16 -3 -q -o "$AISC_ENV_TAR.tmp"
  mv "$AISC_ENV_TAR.tmp" "$AISC_ENV_TAR"
  echo "packed -> $AISC_ENV_TAR"
}

setup_client() {
  [[ -x "$AISC_CLIENT_VENV/bin/python" ]] || "$AISC_CONDA/bin/conda" create -y -p "$AISC_CLIENT_VENV" python=3.12
  "$AISC_CLIENT_VENV/bin/pip" install --upgrade pip
  "$AISC_CLIENT_VENV/bin/pip" install -r "$AISC_CLIENT_DIR/requirements.txt" huggingface_hub
}

setup_assets() {
  local py="$AISC_CLIENT_VENV/bin/python"
  mkdir -p "$(dirname "$AISC_MODEL_DIR")"
  # Same layout the README suggests: a plain directory copied from the HF snapshot.
  "$py" - <<EOF
from huggingface_hub import snapshot_download, hf_hub_download
import os, shutil
snap = snapshot_download("$AISC_MODEL_REPO")
dst = "$AISC_MODEL_DIR"
os.makedirs(dst, exist_ok=True)
for name in os.listdir(snap):
    src, out = os.path.realpath(os.path.join(snap, name)), os.path.join(dst, name)
    if os.path.lexists(out):
        os.remove(out)
    try:
        os.link(src, out)            # real file, no symlink (same filesystem)
    except OSError:
        shutil.copy2(src, out)
print("model ->", dst)
# Dataset used by client/sample_workloads.py (pinned revision).
import sys; sys.path.insert(0, "$AISC_CLIENT_DIR")
import sample_workloads as w
print("data ->", hf_hub_download(w.REPO, w.DATA_FILE, repo_type="dataset", revision=w.REVISION))
EOF
}

case "$what" in
  server) setup_server ;;
  client) setup_client ;;
  assets) setup_assets ;;
  pack) setup_pack ;;
  all) setup_client; setup_assets; setup_server; setup_pack ;;
  *) echo "unknown target: $what" >&2; exit 2 ;;
esac
