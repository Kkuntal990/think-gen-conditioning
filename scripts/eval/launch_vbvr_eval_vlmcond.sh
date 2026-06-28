#!/usr/bin/env bash
# Launch a sharded VBVR-Bench eval for a VLM-CONDITIONED checkpoint and score it.
# Renders k8s/job-vbvr-eval-gen-vlmcond.yaml (conditioned generation, VLM in the
# loop) + reuses k8s/job-vbvr-eval-score.yaml (model-agnostic scoring), and applies
# them — the score Job's initContainer waits for all gen shards, so one invocation
# runs the whole gen->score pipeline. Result -> /outputs/eval/<NAME>.results.log,
# directly comparable to the baseline 0.5636.
#
# Re-stages this branch's source to /outputs/think-gen-vlmcond-src first (the eval
# script run_vbvr_bench_vlmcond.py must be present), via the stager pod.
#
# Usage:
#   scripts/eval/launch_vbvr_eval_vlmcond.sh --name <run> --ckpt PATH [opts]
#     --name NAME        DNS-1123 run id (<=40 chars). REQUIRED.
#     --ckpt PATH        Conditioned checkpoint (.safetensors on the PVC). REQUIRED.
#     --gpu TYPE         rtxa6000 | a100 (default rtxa6000; a100 = priority-0 lane +
#                        more headroom for VLM-resident native-res gen).
#     --shards N         Indexed-Job parallelism (default 8).
#     --max-pixels P     Resolution cap (default 0 = native, authors' protocol).
#     --limit N          Cap samples (0 = all 500; small N for an eval smoke).
#     --gt-base PATH     Bench root (default /outputs/vbvr-bench).
#     --model-dir PATH   HF-prefetched base weights (default /outputs/models/Wan2.2-TI2V-5B).
#     --vlm-model-id ID  Frozen VLM (default Qwen/Qwen3-VL-8B-Thinking).
#     --max-wait SECONDS Scorer's wait for gen (default 43200 = 12h).
#     --gen-only         Apply only the gen Job. --score-only: only the score Job.
#     --no-stage         Skip re-staging source. --dry-run: render + validate only.
set -euo pipefail

NS="svcl-self-improve"
RUN_NAME="" CKPT="" GPU="rtxa6000"
NUM_SHARDS="8" MAX_PIXELS="0" LIMIT="0"
NAME_SUFFIX="" SHARD_OFFSET="0" TOTAL_SHARDS=""   # multi-pool: per-job pods=--shards, global=--total-shards
GT_BASE="/outputs/vbvr-bench"
MODEL_DIR="/outputs/models/Wan2.2-TI2V-5B"
VLM_MODEL_ID="Qwen/Qwen3-VL-8B-Thinking"
VLM_CACHE_ROOT=""   # if set, eval reads pre-extracted features from here (no VLM loaded)
MAX_WAIT_SECONDS="43200"
MODE="all" STAGE=1 DRY_RUN=""
STAGER="think-gen-jupyter"   # persistent helper pod (mounts /outputs); vlmcond-stager is gone

while [ $# -gt 0 ]; do
  case "$1" in
    --name) RUN_NAME="$2"; shift 2 ;;
    --ckpt) CKPT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --shards) NUM_SHARDS="$2"; shift 2 ;;
    --name-suffix) NAME_SUFFIX="$2"; shift 2 ;;     # distinct k8s job name within one run (multi-pool split)
    --shard-offset) SHARD_OFFSET="$2"; shift 2 ;;   # this job's shards = JOB_COMPLETION_INDEX + offset
    --total-shards) TOTAL_SHARDS="$2"; shift 2 ;;   # global shard count (default = --shards)
    --max-pixels) MAX_PIXELS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --gt-base) GT_BASE="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --vlm-model-id) VLM_MODEL_ID="$2"; shift 2 ;;
    --vlm-cache-root) VLM_CACHE_ROOT="$2"; shift 2 ;;   # pre-extracted features dir (parity, no VLM at eval)
    --max-wait) MAX_WAIT_SECONDS="$2"; shift 2 ;;
    --gen-only) MODE="gen"; shift ;;
    --score-only) MODE="score"; shift ;;
    --no-stage) STAGE=0; shift ;;
    --dry-run) DRY_RUN="--dry-run=client"; shift ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

[ -n "$RUN_NAME" ] || { echo "ERROR: --name is required" >&2; exit 2; }
[ -n "$CKPT" ] || { echo "ERROR: --ckpt is required" >&2; exit 2; }
printf '%s' "$RUN_NAME" | grep -Eq '^[a-z0-9]([a-z0-9-]*[a-z0-9])?$' \
  || { echo "ERROR: --name must be DNS-1123 (lowercase a-z 0-9 '-')" >&2; exit 2; }
[ "${#RUN_NAME}" -le 40 ] || { echo "ERROR: --name too long (<=40)" >&2; exit 2; }
case "$GPU" in
  rtxa6000) PRIORITY="" ;;
  a100)     PRIORITY="" ;;   # priority-0: <=8 A100 via a100-limit quota (no opportunistic)
  *) echo "ERROR: --gpu must be rtxa6000 or a100" >&2; exit 2 ;;
esac

: "${TOTAL_SHARDS:=$NUM_SHARDS}"   # default global shard count = this job's pod count
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
K8S_DIR="$ROOT/k8s"
SRC_DEST="/outputs/think-gen-vlmcond-src"

if [ "$STAGE" = 1 ] && [ -z "$DRY_RUN" ]; then
  echo "=== stage source -> PVC:$SRC_DEST (via $STAGER) ==="
  kubectl -n "$NS" exec "$STAGER" -- bash -lc "rm -rf $SRC_DEST && mkdir -p $SRC_DEST"
  tar -C "$ROOT" -cf - src scripts pyproject.toml \
    | kubectl -n "$NS" exec -i "$STAGER" -- tar -C "$SRC_DEST" -xf -
  echo "staged."
fi

render_gen() {
  sed -e "s|@@RUN_NAME@@|$RUN_NAME|g" -e "s|@@NUM_SHARDS@@|$NUM_SHARDS|g" \
      -e "s|@@CKPT@@|$CKPT|g" -e "s|@@VLM_MODEL_ID@@|$VLM_MODEL_ID|g" \
      -e "s|@@VLM_CACHE_ROOT@@|$VLM_CACHE_ROOT|g" \
      -e "s|@@NAME_SUFFIX@@|$NAME_SUFFIX|g" -e "s|@@SHARD_OFFSET@@|$SHARD_OFFSET|g" -e "s|@@TOTAL_SHARDS@@|$TOTAL_SHARDS|g" \
      -e "s|@@MAX_PIXELS@@|$MAX_PIXELS|g" -e "s|@@LIMIT@@|$LIMIT|g" \
      -e "s|@@GT_BASE@@|$GT_BASE|g" -e "s|@@MODEL_DIR@@|$MODEL_DIR|g" \
      -e "s|@@GPU@@|$GPU|g" -e "s|@@PRIORITY@@|$PRIORITY|g" \
      "$K8S_DIR/job-vbvr-eval-gen-vlmcond.yaml"
}
render_score() {
  sed -e "s|@@RUN_NAME@@|$RUN_NAME|g" -e "s|@@NUM_SHARDS@@|$TOTAL_SHARDS|g" \
      -e "s|@@MAX_WAIT_SECONDS@@|$MAX_WAIT_SECONDS|g" -e "s|@@GT_BASE@@|$GT_BASE|g" \
      "$K8S_DIR/job-vbvr-eval-score.yaml"
}

echo "=== eval-vlmcond run='$RUN_NAME' ckpt='$CKPT' gpu=$GPU shards=$NUM_SHARDS limit=$LIMIT ==="
case "$MODE" in
  all)   render_gen | kubectl apply -n "$NS" $DRY_RUN -f -
         render_score | kubectl apply -n "$NS" $DRY_RUN -f - ;;
  gen)   render_gen | kubectl apply -n "$NS" $DRY_RUN -f - ;;
  score) render_score | kubectl apply -n "$NS" $DRY_RUN -f - ;;
esac

if [ -z "$DRY_RUN" ]; then
  echo
  echo "Watch:  kubectl get pods -n $NS -l run=$RUN_NAME -o wide"
  echo "Result: /outputs/eval/$RUN_NAME.results.log"
fi
