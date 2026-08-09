#!/usr/bin/env bash
# Launch the THROWAWAY decodability probe on one A100.
#
# Stages experiments/decodability_probe/ (run_all.py + its two sibling modules
# data_io.py / encode_targets.py) to the /outputs PVC via the cheap no-GPU monitor
# pod (think-gen-mon), then `kubectl apply` the self-contained Job.
#
# The job reads the staged source from /outputs/decodability-probe-src/ (this is
# what run_all.py's PYTHONPATH points at) and writes results to
# /outputs/analysis/decodability_probe/.
#
# Usage: experiments/decodability_probe/launch.sh [--no-stage] [--dry-run]
set -euo pipefail

NS="svcl-self-improve"
POD="think-gen-mon"                       # cheap no-GPU stager/reader pod (k8s/pod-monitor.yaml)
DEST="/outputs/decodability-probe-src"    # must match run_all.py PYTHONPATH in the job yaml
STAGE=1
DRY=""

while [ $# -gt 0 ]; do
  case "$1" in
    --no-stage) STAGE=0; shift ;;
    # --dry-run is a TRUE no-op: also skip staging so it never mutates the PVC /
    # creates the monitor pod. (Use --no-stage on its own if you want to apply
    # against already-staged sources.)
    --dry-run) DRY="--dry-run=client"; STAGE=0; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$ROOT/../.." && pwd)"

if [ "$STAGE" = 1 ]; then
  # The monitor pod is the sanctioned no-GPU PVC-access pod; create it if absent.
  if ! kubectl -n "$NS" get pod "$POD" >/dev/null 2>&1; then
    echo "=== monitor pod '$POD' missing -> creating from k8s/pod-monitor.yaml ==="
    kubectl -n "$NS" apply -f "$REPO_ROOT/k8s/pod-monitor.yaml"
    kubectl -n "$NS" wait --for=condition=Ready "pod/$POD" --timeout=120s
  fi

  echo "=== stage $ROOT -> $POD:$DEST ==="
  kubectl -n "$NS" exec "$POD" -- bash -lc "rm -rf $DEST && mkdir -p $DEST"
  # Tar-pipe the probe sources (exclude caches) so files land DIRECTLY at $DEST
  # (run_all.py + data_io.py + encode_targets.py must be siblings there).
  tar -C "$ROOT" --exclude='__pycache__' --exclude='*.pyc' \
      -cf - run_all.py data_io.py encode_targets.py README.md job-decodability-probe.yaml \
    | kubectl -n "$NS" exec -i "$POD" -- tar -C "$DEST" -xf -
  echo "staged:"; kubectl -n "$NS" exec "$POD" -- bash -lc "ls -1 $DEST"
fi

echo "=== apply Job (namespace $NS) ==="
# A completed/existing Job will NOT re-run on re-apply, and apply errors on
# immutable-field changes. Delete first so "launch again after a fix" actually
# re-runs. This delete-before-apply is safe ONLY because this is a THROWAWAY
# analysis Job — it must NEVER be applied to training jobs (owner policy).
if [ -z "$DRY" ]; then
  kubectl -n "$NS" delete job decodability-probe --ignore-not-found
fi
kubectl -n "$NS" apply $DRY -f "$ROOT/job-decodability-probe.yaml"

if [ -z "$DRY" ]; then
  echo
  echo "Watch:   kubectl -n $NS get pods -l task=decodability-probe -o wide"
  echo "Logs:    kubectl -n $NS logs -l task=decodability-probe -f --tail=40"
  echo "Results: /outputs/analysis/decodability_probe/{report.md,results.json,features.npz,targets.npz}"
  echo "Read:    kubectl -n $NS exec $POD -- cat /outputs/analysis/decodability_probe/report.md"
fi
