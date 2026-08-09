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
#     --gpu TYPE         rtxa6000 | a40 | a100 (default rtxa6000; a40 = 48GB opportunistic
#                        lane via nvidia.com/a40; a100 = priority-0 lane, native-res headroom).
#     --shards N         Indexed-Job parallelism (default 8).
#     --max-pixels P     Resolution cap (default 0 = native, authors' protocol).
#     --limit N          Cap samples (0 = all 500; small N for an eval smoke).
#     --gt-base PATH     Bench root (default /outputs/vbvr-bench).
#     --model-dir PATH   HF-prefetched base weights (default /outputs/models/Wan2.2-TI2V-5B).
#     --vlm-model-id ID  Frozen VLM (default Qwen/Qwen3-VL-8B-Thinking).
#     --plan-cfg MODE    nested (default; Form A plan-marginal guidance, 3 forwards/step)
#                        | legacy (plan in both CFG passes — the old protocol; A/B arm).
#     --plan-cfg-scale S s_P for nested mode (script default 1.5; 0 = exact baseline
#                        text-CFG; sweep {1.0,1.5,2.0}). Invalid with --plan-cfg legacy.
#     --cfg-scale S      s_T text CFG scale (script default 5.0 = Wan TI2V default).
#     --refit-feature-mean N  Old-ckpt fallback: refit connector.feature_mean from N
#                        caches (requires --vlm-cache-root). Default: hard-exit if zero.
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
PLAN_CFG="nested" PLAN_CFG_SCALE="" CFG_SCALE="" REFIT_FEATURE_MEAN=""   # plan-direction CFG knobs
DOMAIN="all"   # clip-split filter: all | in (In-Domain_50) | out (Out-of-Domain_50)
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
    --plan-cfg) PLAN_CFG="$2"; shift 2 ;;
    --plan-cfg-scale) PLAN_CFG_SCALE="$2"; shift 2 ;;
    --cfg-scale) CFG_SCALE="$2"; shift 2 ;;
    --domain) DOMAIN="$2"; shift 2 ;;   # all | in | out (split clips across GPU pools)
    --refit-feature-mean) REFIT_FEATURE_MEAN="$2"; shift 2 ;;
    --max-wait) MAX_WAIT_SECONDS="$2"; shift 2 ;;
    --gen-only) MODE="gen"; shift ;;
    --score-only) MODE="score"; shift ;;
    --no-stage) STAGE=0; shift ;;
    --dry-run) DRY_RUN="--dry-run=client"; shift ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;   # header comment block (lines 2-33)
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

[ -n "$RUN_NAME" ] || { echo "ERROR: --name is required" >&2; exit 2; }
[ -n "$CKPT" ] || { echo "ERROR: --ckpt is required" >&2; exit 2; }
printf '%s' "$RUN_NAME" | grep -Eq '^[a-z0-9]([a-z0-9-]*[a-z0-9])?$' \
  || { echo "ERROR: --name must be DNS-1123 (lowercase a-z 0-9 '-')" >&2; exit 2; }
[ "${#RUN_NAME}" -le 40 ] || { echo "ERROR: --name too long (<=40)" >&2; exit 2; }
# OFFLOAD is GPU-derived: 48GB cards (a6000/a40) need DiffSynth CPU-offload to fit the
# 5B DiT + 8B VLM at native res; the 80GB A100 fits resident -> drop offload for speed.
GPU_AFFINITY=""
case "$GPU" in
  rtxa6000) PRIORITY="" ; OFFLOAD="--offload" ;;
  a40)      PRIORITY="" ; OFFLOAD="--offload" ;;   # 48GB; nvidia.com/a40 dedicated resource
  a100)     PRIORITY="" ; OFFLOAD="" ;;            # 80GB: no offload (faster); <=8 via a100-limit
  *) echo "ERROR: --gpu must be rtxa6000, a40, or a100" >&2; exit 2 ;;
esac
# nvidia.com/a100 covers BOTH 40GB and 80GB A100s on Nautilus, and the a100 lane runs
# WITHOUT offload (assumes 80GB) -> a 40GB node CUDA-OOMs at model load (5B DiT + 8B VLM
# at native res). Pin a100 to 80GB products (SXM4 + PCIe). a6000/a40 target via their own
# per-product resource and need no affinity (leave @@GPU_AFFINITY@@ blank for them).
if [ "$GPU" = "a100" ]; then
  GPU_AFFINITY=$'affinity:\n        nodeAffinity:\n          requiredDuringSchedulingIgnoredDuringExecution:\n            nodeSelectorTerms:\n            - matchExpressions:\n              - key: nvidia.com/gpu.product\n                operator: In\n                values:\n                - NVIDIA-A100-SXM4-80GB\n                - NVIDIA-A100-80GB-PCIe'
fi
case "$PLAN_CFG" in
  nested|legacy) ;;
  *) echo "ERROR: --plan-cfg must be nested or legacy" >&2; exit 2 ;;
esac
if [ "$PLAN_CFG" = "legacy" ] && [ -n "$PLAN_CFG_SCALE" ]; then
  echo "ERROR: --plan-cfg-scale only applies to --plan-cfg nested (legacy has no plan scale)" >&2
  exit 2
fi
if [ -n "$REFIT_FEATURE_MEAN" ] && [ "$REFIT_FEATURE_MEAN" != "0" ] && [ -z "$VLM_CACHE_ROOT" ]; then
  echo "ERROR: --refit-feature-mean needs --vlm-cache-root (the training cache dir)" >&2
  exit 2
fi

# Plan-CFG args are injected into the rendered gen command at an exact template
# anchor ('--limit @@LIMIT@@'); refuse to render if the template drifted.
PLAN_ARGS="--plan-cfg $PLAN_CFG"
if [ -n "$PLAN_CFG_SCALE" ]; then PLAN_ARGS="$PLAN_ARGS --plan-cfg-scale $PLAN_CFG_SCALE"; fi
if [ -n "$CFG_SCALE" ]; then PLAN_ARGS="$PLAN_ARGS --cfg-scale $CFG_SCALE"; fi
if [ -n "$REFIT_FEATURE_MEAN" ]; then PLAN_ARGS="$PLAN_ARGS --refit-feature-mean $REFIT_FEATURE_MEAN"; fi
if [ "$DOMAIN" != "all" ]; then PLAN_ARGS="$PLAN_ARGS --domain $DOMAIN"; fi

: "${TOTAL_SHARDS:=$NUM_SHARDS}"   # default global shard count = this job's pod count
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
K8S_DIR="$ROOT/k8s"
SRC_DEST="/outputs/think-gen-vlmcond-src"

grep -qF -- '--limit @@LIMIT@@' "$K8S_DIR/job-vbvr-eval-gen-vlmcond.yaml" || {
  echo "ERROR: gen template lost the '--limit @@LIMIT@@' anchor; cannot inject plan-CFG args" >&2
  exit 2
}

if [ "$STAGE" = 1 ] && [ -z "$DRY_RUN" ]; then
  echo "=== stage source -> PVC:$SRC_DEST (via $STAGER) ==="
  kubectl -n "$NS" exec "$STAGER" -- bash -lc "rm -rf $SRC_DEST && mkdir -p $SRC_DEST"
  tar -C "$ROOT" -cf - src scripts pyproject.toml \
    | kubectl -n "$NS" exec -i "$STAGER" -- tar -C "$SRC_DEST" -xf -
  echo "staged."
fi

render_gen() {
  # First expression rides on the exact '--limit @@LIMIT@@' anchor (checked above)
  # to append the plan-CFG args; the later @@LIMIT@@ substitution then fills both.
  sed -e "s|--limit @@LIMIT@@|--limit @@LIMIT@@ $PLAN_ARGS|" \
      -e "s|@@RUN_NAME@@|$RUN_NAME|g" -e "s|@@NUM_SHARDS@@|$NUM_SHARDS|g" \
      -e "s|@@CKPT@@|$CKPT|g" -e "s|@@VLM_MODEL_ID@@|$VLM_MODEL_ID|g" \
      -e "s|@@VLM_CACHE_ROOT@@|$VLM_CACHE_ROOT|g" \
      -e "s|@@NAME_SUFFIX@@|$NAME_SUFFIX|g" -e "s|@@SHARD_OFFSET@@|$SHARD_OFFSET|g" -e "s|@@TOTAL_SHARDS@@|$TOTAL_SHARDS|g" \
      -e "s|@@MAX_PIXELS@@|$MAX_PIXELS|g" -e "s|@@LIMIT@@|$LIMIT|g" \
      -e "s|@@GT_BASE@@|$GT_BASE|g" -e "s|@@MODEL_DIR@@|$MODEL_DIR|g" \
      -e "s|@@GPU@@|$GPU|g" -e "s|@@PRIORITY@@|$PRIORITY|g" \
      -e "s|@@OFFLOAD@@|$OFFLOAD|g" \
      "$K8S_DIR/job-vbvr-eval-gen-vlmcond.yaml" \
    | GPU_AFFINITY="$GPU_AFFINITY" python3 -c 'import os,sys; sys.stdout.write(sys.stdin.read().replace("@@GPU_AFFINITY@@", os.environ["GPU_AFFINITY"]))'
}
render_score() {
  sed -e "s|@@RUN_NAME@@|$RUN_NAME|g" -e "s|@@NUM_SHARDS@@|$TOTAL_SHARDS|g" \
      -e "s|@@MAX_WAIT_SECONDS@@|$MAX_WAIT_SECONDS|g" -e "s|@@GT_BASE@@|$GT_BASE|g" \
      "$K8S_DIR/job-vbvr-eval-score.yaml"
}

echo "=== eval-vlmcond run='$RUN_NAME' ckpt='$CKPT' gpu=$GPU shards=$NUM_SHARDS limit=$LIMIT plan-cfg: $PLAN_ARGS ==="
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
