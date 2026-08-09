#!/usr/bin/env bash
# Stage this branch's source ISOLATED and launch the Phase-1 hidden-state extraction.
#
# Isolated staging is not optional: /outputs/think-gen-src is imported at runtime by other
# jobs, and overwriting it mid-run has corrupted an in-flight run before.
#
# Usage:
#   scripts/data/launch_planprobe.sh --arm all|blind|oracle_a|oracle_b [--shards N]
#                                    [--smoke] [--no-stage] [--dry-run]
set -euo pipefail

NS=svcl-self-improve
ARM="all"
SHARDS=4
LIMIT=0
STAGE=1
DRY=""
SRC_DEST=/outputs/planprobe-src
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) ARM="$2"; shift 2 ;;
    --shards) SHARDS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --smoke) LIMIT=20; SHARDS=1; shift ;;
    --no-stage) STAGE=0; shift ;;
    --dry-run) DRY="--dry-run=client"; shift ;;
    *) echo "unknown flag $1" >&2; exit 2 ;;
  esac
done

if [[ "$ARM" == "all" ]]; then ARMS=(blind oracle_a oracle_b); else ARMS=("$ARM"); fi

if [[ "$STAGE" == "1" ]]; then
  echo "=== staging source -> $SRC_DEST (isolated) ==="
  tar -cf - --exclude='__pycache__' --exclude='*.pyc' -C "$REPO" src scripts pyproject.toml \
    | kubectl exec -i think-gen-mon -n "$NS" -- sh -c \
      "rm -rf $SRC_DEST && mkdir -p $SRC_DEST && tar -x -C $SRC_DEST"
  echo "staged."
fi

for arm in "${ARMS[@]}"; do
  arm_dns="${arm//_/-}"
  case "$arm" in
    blind)             mem=0.55; batch=24; maxlen=8192  ;;
    oracle_a|oracle_b) mem=0.50; batch=8;  maxlen=12288 ;;
    *)                 mem=0.55; batch=8;  maxlen=8192  ;;
  esac
  echo "=== launching arm=$arm shards=$SHARDS limit=$LIMIT (batch=$batch mem=$mem len=$maxlen) ==="
  sed -e "s|@@ARM@@|$arm|g" \
      -e "s|@@ARM_DNS@@|$arm_dns|g" \
      -e "s|@@NUM_SHARDS@@|$SHARDS|g" \
      -e "s|@@BATCH@@|$batch|g" \
      -e "s|@@VLLM_MEM@@|$mem|g" \
      -e "s|@@MAX_LEN@@|$maxlen|g" \
      -e "s|@@LIMIT@@|$LIMIT|g" \
      "$REPO/k8s/job-planprobe-extract.yaml" \
    | kubectl apply -n "$NS" $DRY -f -
done

echo
echo "Watch:    kubectl get pods -n $NS -l task=planprobe-extract -o wide"
echo "Progress: kubectl logs -n $NS -l task=planprobe-extract --tail=5 --prefix"
