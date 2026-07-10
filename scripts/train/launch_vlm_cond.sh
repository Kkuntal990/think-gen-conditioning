#!/usr/bin/env bash
# Launch the VLM-conditioned Wan2.2-TI2V-5B fine-tune (or a smoke of it).
#
# Renders k8s/job-wan-ti2v-5b-vlm-cond.yaml and applies it. Re-stages THIS
# branch's source to the PVC first (the new train_vlm_cond.py / build_vlm_metadata.py
# must be present at /outputs/think-gen-vlmcond-src), via a stager pod with /outputs
# mounted (default: vlmcond-stager).
#
# Two modes:
#   --mode smoke  2xA100, 41 frames, 8 clips, save_steps 50  -> validates the
#                 DeepSpeed + connector + gated-branch + find_unused path end to end
#                 on whatever caches exist (run ANYTIME during extraction).
#   --mode full   4xA100, 209 frames, ALL caches, save_steps 2000 -> the real run,
#                 matched to the 0.5636 baseline except for the conditioning.
#                 Launch only AFTER extraction completes (full cache coverage).
#
# Usage:
#   scripts/train/launch_vlm_cond.sh --mode smoke [opts]
#   scripts/train/launch_vlm_cond.sh --mode full  [opts]
#     --train-mode full|bridge|lora  trainable surface (default full; lora = rank-32
#                                DiT adapter @ lr 1e-4 + connector + branches)
#     --gpus N                   override A100 count
#     --num-latents N            connector output tokens (default 128)
#     --frames N                 num_frames cap override
#     --limit N                  metadata clip cap (0 = all)
#     --save-steps N             checkpoint cadence override
#     --text-dropout P           ControlNet text-dropout prob (S1 triage arm:
#                                0 = arm A, 0.5 = arm B); folded into the run tag
#     --no-stage                 skip re-staging source to the PVC
#     --dry-run                  render + client-validate only
set -euo pipefail

NS="svcl-self-improve"
MODE="full"
TRAIN_MODE="full"
GPUS="" NUM_LATENTS="128" FRAMES="" LIMIT="" SAVE_STEPS=""
ZERO_STAGE="2" METRICS_EVERY="100" METRICS_UTIL_EVERY="500"
STAGE=1
DRY=""
STAGER="think-gen-jupyter"   # persistent helper pod (mounts /outputs); the old vlmcond-stager is gone
LORA_RANK="32"
LORA_TARGET_MODULES="q,k,v,o,ffn.0,ffn.2"
TEXT_DROPOUT="0"

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --train-mode) TRAIN_MODE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --num-latents) NUM_LATENTS="$2"; shift 2 ;;
    --frames) FRAMES="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --save-steps) SAVE_STEPS="$2"; shift 2 ;;
    --zero-stage) ZERO_STAGE="$2"; shift 2 ;;
    --metrics-every) METRICS_EVERY="$2"; shift 2 ;;
    --metrics-util-every) METRICS_UTIL_EVERY="$2"; shift 2 ;;
    --text-dropout) TEXT_DROPOUT="$2"; shift 2 ;;
    --no-stage) STAGE=0; shift ;;
    --dry-run) DRY="--dry-run=client"; shift ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

# Trainable surface + matched LR per mode. LoRA baseline uses lr 1e-4 (10x full-FT's
# 1e-5); the TAG keeps lora/full/bridge runs in separate job + output names.
case "$TRAIN_MODE" in
  full)   TRAINABLE_ARGS="--trainable_models dit"; LR="1e-5"; TAG="full" ;;
  bridge) TRAINABLE_ARGS="--trainable_models dit"; LR="1e-5"; TAG="bridge" ;;
  lora)   TRAINABLE_ARGS="--lora_base_model dit --lora_target_modules ${LORA_TARGET_MODULES} --lora_rank ${LORA_RANK}"; LR="1e-4"; TAG="lora" ;;
  *) echo "ERROR: --train-mode must be full|bridge|lora" >&2; exit 2 ;;
esac

# S1 triage: fold the text-dropout prob into the tag so arm A (td0) and arm B
# (td50) get distinct job names, output dirs, and metadata CSVs (no collision /
# no concurrent-write race when both arms run at once). 0 -> td0, 0.5 -> td50.
TDTAG=$(awk -v p="$TEXT_DROPOUT" 'BEGIN{printf "td%d", p*100}')
TAG="${TAG}-${TDTAG}"

case "$MODE" in
  smoke)
    JOB_NAME="wan-ti2v-5b-vlm-cond-${TAG}-smoke"
    : "${GPUS:=2}"; : "${FRAMES:=41}"; : "${LIMIT:=8}"; : "${SAVE_STEPS:=50}"
    VLM_METADATA_PATH="/outputs/vbvr/Wan2.2-TI2V-5B/metadata_vlm_smoke.csv"
    OUTPUT_PATH="/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-${TAG}-smoke"
    PRIORITY=""   # priority 0 (less preemptible); <=8 A100 via a100-limit quota, matches main jobs
    ;;
  full)
    JOB_NAME="wan-ti2v-5b-vlm-cond-${TAG}"
    : "${GPUS:=4}"; : "${FRAMES:=209}"; : "${LIMIT:=0}"; : "${SAVE_STEPS:=4000}"
    # Metadata content depends ONLY on (base, cache_root, limit) — not the arm/mode/
    # text_dropout — so share ONE canonical CSV across arms & runs (keyed by limit so
    # a capped run can't reuse the full one). The template reuses it if present,
    # skipping the ~45-min cephfs stat-scan; only the first cold run builds it.
    if [ "$LIMIT" = "0" ]; then MDNAME="metadata_vlm_full"; else MDNAME="metadata_vlm_limit${LIMIT}"; fi
    VLM_METADATA_PATH="/outputs/vbvr/Wan2.2-TI2V-5B/${MDNAME}.csv"
    OUTPUT_PATH="/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-${TAG}"
    PRIORITY=""   # priority 0 (less preemptible), matched to baseline; <=8 A100 cap
    ;;
  *) echo "ERROR: --mode must be smoke or full" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC_DEST="/outputs/think-gen-vlmcond-src"

if [ "$STAGE" = 1 ]; then
  echo "=== stage source -> PVC:$SRC_DEST (via $STAGER) ==="
  kubectl -n "$NS" exec "$STAGER" -- bash -lc "rm -rf $SRC_DEST && mkdir -p $SRC_DEST"
  tar -C "$ROOT" -cf - src scripts pyproject.toml \
    | kubectl -n "$NS" exec -i "$STAGER" -- tar -C "$SRC_DEST" -xf -
  echo "staged."
fi

echo "=== apply $JOB_NAME: mode=$MODE train-mode=$TRAIN_MODE lr=$LR gpus=$GPUS frames=$FRAMES limit=$LIMIT N=$NUM_LATENTS save_steps=$SAVE_STEPS text_dropout=$TEXT_DROPOUT ==="
sed -e "s|@@JOB_NAME@@|$JOB_NAME|g" \
    -e "s|@@PRIORITY@@|$PRIORITY|g" \
    -e "s|@@NUM_GPUS@@|$GPUS|g" \
    -e "s|@@NUM_FRAMES@@|$FRAMES|g" \
    -e "s|@@META_LIMIT@@|$LIMIT|g" \
    -e "s|@@SAVE_STEPS@@|$SAVE_STEPS|g" \
    -e "s|@@VLM_TRAIN_MODE@@|$TRAIN_MODE|g" \
    -e "s|@@VLM_NUM_LATENTS@@|$NUM_LATENTS|g" \
    -e "s|@@ZERO_STAGE@@|$ZERO_STAGE|g" \
    -e "s|@@METRICS_EVERY@@|$METRICS_EVERY|g" \
    -e "s|@@METRICS_UTIL_EVERY@@|$METRICS_UTIL_EVERY|g" \
    -e "s|@@TEXT_DROPOUT@@|$TEXT_DROPOUT|g" \
    -e "s|@@VLM_METADATA_PATH@@|$VLM_METADATA_PATH|g" \
    -e "s|@@OUTPUT_PATH@@|$OUTPUT_PATH|g" \
    -e "s|@@TRAINABLE_ARGS@@|$TRAINABLE_ARGS|g" \
    -e "s|@@LEARNING_RATE@@|$LR|g" \
    "$ROOT/k8s/job-wan-ti2v-5b-vlm-cond.yaml" \
  | kubectl apply -n "$NS" $DRY -f -

if [ -z "$DRY" ]; then
  echo
  echo "Watch:    kubectl -n $NS get pods -l task=$JOB_NAME -o wide"
  echo "Logs:     kubectl -n $NS logs -l task=$JOB_NAME -f --tail=20"
  echo "Output:   $OUTPUT_PATH"
fi
