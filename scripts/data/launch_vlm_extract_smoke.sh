#!/usr/bin/env bash
# Smoke-test the VLM feature extractor on the cluster (1-2 VBVR clips).
#
# Applies k8s/pod-vlm-extract-smoke.yaml, stages THIS branch's source (incl.
# uncommitted files — git archive can't, so we tar the working tree), runs
# scripts/data/extract_vlm_features.py on --limit clips, then loads one cache and
# prints its shapes + reasoning text. The pod uses an A6000 (off the a100 quota);
# a frozen 4B fits in 48 GB.
#
# Usage:
#   scripts/data/launch_vlm_extract_smoke.sh [opts]
#     --parquet PATH    VBVR metadata.parquet on the PVC (default /outputs/vbvr/data/metadata.parquet)
#     --base PATH       Root *_path fields resolve to   (default /outputs/vbvr)
#     --out PATH        Cache output dir                 (default /outputs/vbvr/vlm_cache/smoke-qwen3vl4b-planning)
#     --limit N         Clips to extract                 (default 2)
#     --generators G    Comma-separated generators       (default: any)
#     --reuse           Skip apply; reuse a running pod (pod is left running either way)
#     --run-only        Skip apply+stage; just re-run the extractor + inspect
#
# Prereq: the VBVR metadata.parquet + extracted clips must already be on the PVC
# (scripts/data/download_vbvr.py). Confirm the --parquet path if unsure.
set -euo pipefail

NS="svcl-self-improve"
POD="vlm-extract-smoke"
PARQUET="/outputs/vbvr/data/metadata.parquet"
BASE="/outputs/vbvr"
OUT="/outputs/vbvr/vlm_cache/smoke-qwen3vl4b-planning"
LIMIT="2"
GENERATORS=""
DO_APPLY=1
DO_STAGE=1

while [ $# -gt 0 ]; do
  case "$1" in
    --parquet) PARQUET="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --generators) GENERATORS="$2"; shift 2 ;;
    --reuse) DO_APPLY=0; shift ;;
    --run-only) DO_APPLY=0; DO_STAGE=0; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MANIFEST="$ROOT/k8s/pod-vlm-extract-smoke.yaml"

if [ "$DO_APPLY" = 1 ]; then
  echo "=== apply pod $POD ==="
  kubectl apply -n "$NS" -f "$MANIFEST"
  echo "=== wait for pod Running ==="
  kubectl -n "$NS" wait --for=condition=Ready "pod/$POD" --timeout=600s
fi

if [ "$DO_STAGE" = 1 ]; then
  echo "=== wait for in-pod setup (deps install) ==="
  # Pod is Ready before pip finishes; poll the marker the pod writes when done.
  for _ in $(seq 1 120); do
    if kubectl -n "$NS" exec "$POD" -- test -f /workspace/.setup-done 2>/dev/null; then
      break
    fi
    sleep 10
  done
  kubectl -n "$NS" exec "$POD" -- test -f /workspace/.setup-done

  echo "=== stage branch source (tar working tree -> pod:/workspace/think-gen) ==="
  tar -C "$ROOT" -cf - src scripts pyproject.toml \
    | kubectl -n "$NS" exec -i "$POD" -- tar -C /workspace/think-gen -xf -
fi

GEN_FLAG=""
[ -n "$GENERATORS" ] && GEN_FLAG="--generators $GENERATORS"

echo "=== run extractor (limit=$LIMIT, out=$OUT) ==="
kubectl -n "$NS" exec "$POD" -- bash -lc "
  PYTHONPATH=/workspace/think-gen/src python /workspace/think-gen/scripts/data/extract_vlm_features.py \
    --parquet '$PARQUET' --base-path '$BASE' --out '$OUT' \
    --limit '$LIMIT' $GEN_FLAG --require-video-exists \
    --prompt-variant planning --tap-policy multi_no_final --tap-count 8 \
    --pool none --max-think-tokens 256 --max-new-tokens 1024 \
    --dtype bfloat16 --device cuda --save-think-text
"

echo "=== inspect one cache ==="
kubectl -n "$NS" exec "$POD" -- bash -lc "OUT='$OUT' python - <<'PY'
import os, glob, collections, torch
files = sorted(glob.glob(os.path.join(os.environ['OUT'], '**', '*.pt'), recursive=True))
print('caches written:', len(files))
assert files, 'no cache files produced'
d = torch.load(files[0], map_location='cpu', weights_only=False)
print('video       :', d['video'])
print('hidden      :', tuple(d['hidden'].shape), d['hidden'].dtype, '(expect [8, T, 2560])')
print('tap_layers  :', d['tap_layers'])
print('regions     :', dict(collections.Counter(d['token_region'].tolist())), '(1=img 2=instr 3=think)')
print('gen think tok:', d['num_think_tokens_generated'])
print('--- THINK (head) ---'); print((d.get('think_text') or '')[:500])
print('--- ANSWER (head) ---'); print((d.get('answer_text') or '')[:500])
PY"

echo
echo "Smoke test done. Cache under: $OUT"
echo "Re-run quickly:   scripts/data/launch_vlm_extract_smoke.sh --run-only"
echo "Delete the pod:   kubectl -n $NS delete pod $POD"
