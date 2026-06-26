#!/usr/bin/env bash
# Launch the sharded VLM feature-extraction Job on the cluster.
#
# Runs @@NUM_PODS@@ GPU pods, each running --procs concurrent extraction
# processes on its one GPU (a single Qwen-4B process barely uses an 80GB A100, so
# we pack several to saturate it). Total shards = pods * procs. Stages THIS
# branch's source to the PVC first (needs a stager pod up with /outputs mounted).
#
# Usage:
#   scripts/data/launch_vlm_extract.sh [opts]
#     --gpu TYPE       a100 | rtxa6000     (default a100; priority-0, <=8 A100 quota)
#     --pods N         GPU pods / A100s    (default 4)
#     --procs K        processes per GPU   (default 5)  -> total shards = pods*procs
#     --metadata PATH  training metadata.csv (default the baseline training set)
#     --out PATH       cache output dir    (default /outputs/vbvr/vlm_cache/qwen3vl4b-planning)
#     --limit N        cap clips before sharding (default 0 = ALL ~115k)
#     --stage          (re)stage source to the PVC via the stager pod first
#     --dry-run        render + client-validate only
set -euo pipefail

NS="svcl-self-improve"
GPU="a100"
PODS="4"
PROCS="5"
METADATA="/outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv"
OUT="/outputs/vbvr/vlm_cache/qwen3vl4b-planning"
LIMIT="0"
STAGE=0
DRY=""

while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --pods) PODS="$2"; shift 2 ;;
    --procs) PROCS="$2"; shift 2 ;;
    --metadata) METADATA="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --stage) STAGE=1; shift ;;
    --dry-run) DRY="--dry-run=client"; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

case "$GPU" in
  a100)     GPU_RES="a100"; PRIORITY="" ;;   # priority-0: <=8 A100 via a100-limit quota, far less preemptible than opportunistic (matches the main training jobs)
  rtxa6000) GPU_RES="rtxa6000"; PRIORITY="" ;;
  *) echo "ERROR: --gpu must be a100 or rtxa6000" >&2; exit 2 ;;
esac
NUM_SHARDS=$((PODS * PROCS))

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC_DEST="/outputs/think-gen-vlmcond-src"
STAGER="vlmcond-stager"

if [ "$STAGE" = 1 ]; then
  echo "=== stage source -> PVC:$SRC_DEST (via $STAGER) ==="
  kubectl -n "$NS" exec "$STAGER" -- bash -lc "rm -rf $SRC_DEST && mkdir -p $SRC_DEST"
  tar -C "$ROOT" -cf - src scripts pyproject.toml \
    | kubectl -n "$NS" exec -i "$STAGER" -- tar -C "$SRC_DEST" -xf -
  echo "staged."
fi

echo "=== apply Job: $PODS x $GPU pods, $PROCS procs each = $NUM_SHARDS shards, limit=$LIMIT ==="
sed -e "s|@@NUM_PODS@@|$PODS|g" \
    -e "s|@@NUM_SHARDS@@|$NUM_SHARDS|g" \
    -e "s|@@PROCS_PER_POD@@|$PROCS|g" \
    -e "s|@@GPU@@|$GPU_RES|g" \
    -e "s|@@PRIORITY@@|$PRIORITY|g" \
    -e "s|@@METADATA@@|$METADATA|g" \
    -e "s|@@OUT@@|$OUT|g" \
    -e "s|@@LIMIT@@|$LIMIT|g" \
    "$ROOT/k8s/job-vlm-extract.yaml" \
  | kubectl apply -n "$NS" $DRY -f -

if [ -z "$DRY" ]; then
  echo
  echo "Watch:    kubectl -n $NS get pods -l task=vlm-extract -o wide"
  echo "Progress: kubectl -n $NS logs -l task=vlm-extract --tail=3 --prefix"
  echo "Caches:   $OUT"
fi
