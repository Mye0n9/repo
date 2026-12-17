#!/usr/bin/env bash
# SUBMIT = push a NEW tag to GHCR. Each new tag is one official submission (max 1/day, 00:00 KST
# reset; an evaluation error also uses up the day). Run only by hand, after a local ELIGIBLE judge.
#   scripts/submit.sh <tag> <results/run-dir-that-passed>
set -euo pipefail
source "$(dirname "$0")/env.sh"
TAG="${1:?tag}"; RUN="${2:?results dir of the run that passed judge.py}"
[[ "$TAG" != latest && "$TAG" != aisc-registration ]] || { echo "tag '$TAG' is not accepted as a submission" >&2; exit 2; }
[[ "$TAG" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] || { echo "invalid docker tag: $TAG" >&2; exit 2; }
[[ -t 0 ]] || { echo "refusing: submit.sh must be run interactively" >&2; exit 2; }
python3 -c "import json,sys; sys.exit(0 if json.load(open('$RUN/judge.json'))['eligible'] else 1)" \
  || { echo "refusing: $RUN/judge.json is missing or not ELIGIBLE" >&2; exit 2; }
docker image inspect "$AISC_IMAGE:$TAG" >/dev/null || { echo "image $AISC_IMAGE:$TAG not built" >&2; exit 2; }
echo "About to SUBMIT $AISC_IMAGE:$TAG (uses today's only submission)."
echo "  config in image: $(docker image inspect -f '{{index .Config.Labels "aisc.config"}} @ {{index .Config.Labels "aisc.git"}}' "$AISC_IMAGE:$TAG")"
echo "  local judge:     $RUN"
read -r -p "Type the tag again to confirm: " again
[[ "$again" == "$TAG" ]] || { echo "aborted"; exit 1; }
docker push "$AISC_IMAGE:$TAG"
echo "pushed. Check the GitHub Release created for tag $TAG (Actions tab) within ~1 minute."
