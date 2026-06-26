#!/usr/bin/env bash
# Launch the vLLM-accelerated VLM feature-extraction Job.
#
# Renders k8s/job-vlm-extract-vllm.yaml and applies it. One vLLM proc/pod
# (continuous batching) instead of the HF job's 5 batch-1 procs. Writes the SAME
# .pt cache format, so it resumes over whatever the HF job already produced.
#
#   --mode smoke   1 pod, --limit 32, SEPARATE out dir (...-vllmsmoke),
#                  --save-think-text, opportunistic priority (does NOT take the
#                  priority-0 8-A100 lane the running HF job holds). For validation
#                  + a real clips/hr benchmark before the full switch-over.
#   --mode full    8 pods = 8 shards, all clips, the REAL cache dir, priority-0.
#
# Source staging: the busybox stager pod is gone (Nautilus rejects low-util pods),
# so we copy extract_vlm_features_vllm.py straight into a running pod that mounts
# /outputs (the PVC). Override the donor with --stage-pod.
#
# Usage: scripts/data/launch_vlm_extract_vllm.sh --mode smoke|full [opts]
#   --gpu a100|rtxa6000 (default a100)   --batch N (smoke 32 / full 64)
#   --vllm-gpu-mem F (default 0.7)       --no-stage   --dry-run
set -euo pipefail

NS="svcl-self-improve"
MODE="" GPU="a100" BATCH="" VLLM_GPU_MEM="0.7" MAX_NEW_TOKENS="2048"
LIMIT_OVERRIDE="" PRIORITY_OVERRIDE="" EXTRA_OVERRIDE=""
PODS_OVERRIDE="" OUT_OVERRIDE="" STRATIFY=0
METADATA="/outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv"
REAL_OUT="/outputs/vbvr/vlm_cache/qwen3vl4b-planning"
MODEL_ID="Qwen/Qwen3-VL-4B-Thinking"
STAGE=1 DRY="" STAGE_POD=""

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --vllm-gpu-mem) VLLM_GPU_MEM="$2"; shift 2 ;;
    --limit) LIMIT_OVERRIDE="$2"; shift 2 ;;
    --priority) PRIORITY_OVERRIDE="$2"; shift 2 ;;   # prio0 | opportunistic
    --overwrite) EXTRA_OVERRIDE="--overwrite"; shift ;;
    --model) MODEL_ID="$2"; shift 2 ;;               # e.g. Qwen/Qwen3-VL-8B-Thinking
    --pods) PODS_OVERRIDE="$2"; shift 2 ;;           # shards = pods = A100 count
    --out) OUT_OVERRIDE="$2"; shift 2 ;;             # custom cache dir (diagnostics)
    --stratify) STRATIFY=1; shift ;;                 # even spread across families
    --metadata) METADATA="$2"; shift 2 ;;
    --stage-pod) STAGE_POD="$2"; shift 2 ;;
    --no-stage) STAGE=0; shift ;;
    --dry-run) DRY="--dry-run=client"; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  smoke)
    JOB_NAME="vlm-extract-vllm-smoke"; NUM_PODS=1; LIMIT=32
    OUT="${REAL_OUT}-vllmsmoke"; EXTRA_ARGS="--save-think-text"
    : "${BATCH:=32}"; PRIORITY="priorityClassName: opportunistic" ;;
  full)
    JOB_NAME="vlm-extract-vllm"; NUM_PODS=8; LIMIT=0
    OUT="$REAL_OUT"; EXTRA_ARGS="--save-think-text"  # ~free; makes every cache inspectable
    : "${BATCH:=64}"; PRIORITY="" ;;
  *) echo "ERROR: --mode must be smoke or full" >&2; exit 2 ;;
esac
# overrides (e.g. run a smoke at priority-0 on a freed lane, custom limit, re-extract)
[ -n "$LIMIT_OVERRIDE" ] && LIMIT="$LIMIT_OVERRIDE"
[ -n "$EXTRA_OVERRIDE" ] && EXTRA_ARGS="$EXTRA_ARGS $EXTRA_OVERRIDE"
[ -n "$PODS_OVERRIDE" ] && NUM_PODS="$PODS_OVERRIDE"
[ -n "$OUT_OVERRIDE" ] && OUT="$OUT_OVERRIDE"
[ "$STRATIFY" = 1 ] && EXTRA_ARGS="$EXTRA_ARGS --stratify"
case "$PRIORITY_OVERRIDE" in
  prio0) PRIORITY="" ;;
  opportunistic) PRIORITY="priorityClassName: opportunistic" ;;
esac
case "$GPU" in a100|rtxa6000) ;; *) echo "ERROR: --gpu a100|rtxa6000" >&2; exit 2 ;; esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC_DEST="/outputs/think-gen-vlmcond-src"

if [ "$STAGE" = 1 ] && [ -z "$DRY" ]; then
  POD="$STAGE_POD"
  if [ -z "$POD" ]; then  # any Running pod that mounts /outputs
    POD=$(kubectl -n "$NS" get pods -l task=vlm-extract \
      --field-selector=status.phase=Running -o name 2>/dev/null | head -1 | sed 's#pod/##')
  fi
  [ -n "$POD" ] || { echo "ERROR: no running pod to stage through; pass --stage-pod" >&2; exit 2; }
  echo "=== stage scripts -> PVC:$SRC_DEST/scripts (via $POD) ==="
  tar -C "$ROOT" -cf - scripts src/think_gen \
    | kubectl -n "$NS" exec -i "$POD" -c extract -- tar -C "$SRC_DEST" -xf -
  echo "staged."
fi

# prompt is ~1168 tokens (1024 image + instruction); leave generous headroom.
MAX_MODEL_LEN=$((MAX_NEW_TOKENS + 2048))
echo "=== vllm-extract mode=$MODE pods=$NUM_PODS batch=$BATCH max_new=$MAX_NEW_TOKENS max_len=$MAX_MODEL_LEN out=$OUT ==="
sed -e "s|@@JOB_NAME@@|$JOB_NAME|g" -e "s|@@NUM_PODS@@|$NUM_PODS|g" \
    -e "s|@@GPU@@|$GPU|g" -e "s|@@PRIORITY@@|$PRIORITY|g" \
    -e "s|@@METADATA@@|$METADATA|g" -e "s|@@OUT@@|$OUT|g" \
    -e "s|@@MODEL_ID@@|$MODEL_ID|g" -e "s|@@LIMIT@@|$LIMIT|g" \
    -e "s|@@BATCH@@|$BATCH|g" -e "s|@@VLLM_GPU_MEM@@|$VLLM_GPU_MEM|g" \
    -e "s|@@MAX_NEW_TOKENS@@|$MAX_NEW_TOKENS|g" -e "s|@@MAX_MODEL_LEN@@|$MAX_MODEL_LEN|g" \
    -e "s|@@EXTRA_ARGS@@|$EXTRA_ARGS|g" \
    "$ROOT/k8s/job-vlm-extract-vllm.yaml" \
  | kubectl apply -n "$NS" $DRY -f -

if [ -z "$DRY" ]; then
  echo
  echo "Watch:    kubectl -n $NS get pods -l task=vlm-extract-vllm -o wide"
  echo "Progress: kubectl -n $NS logs -l task=vlm-extract-vllm --tail=5 --prefix"
  echo "Caches:   $OUT"
fi
