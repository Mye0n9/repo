#!/usr/bin/env bash
# Build the submission image locally (needs Docker). Does NOT push.
#   scripts/build_image.sh configs/dev.env <tag>
# The image gets a local tag aisc-local:<tag> and $AISC_IMAGE:<tag>; test it with
#   scripts/run_local_eval.sh --mode docker --image aisc-local:<tag> --config configs/dev.env ...
set -euo pipefail
source "$(dirname "$0")/env.sh"
CONFIG="${1:?config profile}"; TAG="${2:?tag}"
cd "$AISC_REPO"
docker build -f server/Dockerfile --build-arg CONFIG="$CONFIG" \
  --label "aisc.config=$CONFIG" --label "aisc.git=$(git rev-parse --short HEAD)" \
  -t "aisc-local:$TAG" -t "$AISC_IMAGE:$TAG" .
echo "built aisc-local:$TAG and $AISC_IMAGE:$TAG (not pushed)"
