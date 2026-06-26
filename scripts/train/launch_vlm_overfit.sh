#!/usr/bin/env bash
# Run the VLM→WAN overfit smoke test on the cluster (1 A100).
#
# Applies k8s/pod-vlm-overfit.yaml, stages THIS branch's source (incl. uncommitted
# files) into the pod, and runs scripts/train/overfit_vlm_cond.py against the
# cached features already on the PVC. Success = loss drops + gates leave zero.
#
# Usage:
#   scripts/train/launch_vlm_overfit.sh [opts]
#     --cache-dir D   VLM cache dir rel. to /outputs/vbvr
#                     (default vlm_cache/smoke-qwen3vl4b-planning)
#     --steps N       overfit steps (default 100)
#     --reuse         skip apply; reuse a running pod (re-stage + re-run)
#     --run-only      skip apply+stage; just re-run the harness
set -euo pipefail

NS="svcl-self-improve"
POD="vlm-overfit"
CACHE_DIR="vlm_cache/smoke-qwen3vl4b-planning"
STEPS="100"
DO_APPLY=1
DO_STAGE=1

while [ $# -gt 0 ]; do
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --reuse) DO_APPLY=0; shift ;;
    --run-only) DO_APPLY=0; DO_STAGE=0; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MANIFEST="$ROOT/k8s/pod-vlm-overfit.yaml"

if [ "$DO_APPLY" = 1 ]; then
  echo "=== apply pod $POD (A6000) ==="
  kubectl apply -n "$NS" -f "$MANIFEST"
  echo "=== wait for pod Ready ==="
  kubectl -n "$NS" wait --for=condition=Ready "pod/$POD" --timeout=900s
fi

if [ "$DO_STAGE" = 1 ]; then
  echo "=== wait for in-pod setup (DiffSynth install) ==="
  for _ in $(seq 1 180); do
    if kubectl -n "$NS" exec "$POD" -- test -f /workspace/.setup-done 2>/dev/null; then break; fi
    sleep 10
  done
  kubectl -n "$NS" exec "$POD" -- test -f /workspace/.setup-done
  echo "=== stage branch source -> pod:/workspace/think-gen ==="
  tar -C "$ROOT" -cf - src scripts pyproject.toml \
    | kubectl -n "$NS" exec -i "$POD" -- tar -C /workspace/think-gen -xf -
fi

echo "=== run overfit harness (steps=$STEPS, cache=$CACHE_DIR) ==="
kubectl -n "$NS" exec "$POD" -- bash -lc "
  PYTHONPATH=/workspace/think-gen/src python /workspace/think-gen/scripts/train/overfit_vlm_cond.py \
    --ds-dir /workspace/DiffSynth-Studio \
    --base-path /outputs/vbvr --cache-dir '$CACHE_DIR' \
    --model-dir /outputs/models/Wan2.2-TI2V-5B \
    --steps '$STEPS' --height 384 --width 384 --num-frames 41
"

echo
echo "Re-run quickly:  scripts/train/launch_vlm_overfit.sh --run-only"
echo "Delete the pod:  kubectl -n $NS delete pod $POD"
