#!/usr/bin/env bash
# Launch the VLM-conditioned Wan2.2-TI2V-5B fine-tune (or a smoke of it).
#
# Renders k8s/job-wan-ti2v-5b-vlm-cond.yaml and applies it. Re-stages THIS branch's
# source to the PVC first (train_vlm_cond.py etc. must be present at $SRC_DEST), via a
# cheap no-GPU stager pod with /outputs mounted (think-gen-mon).
#
# The DEFAULT recipe is the validated A1 arm: anchor losses (angular disp) + fixed-scale
# 0.01 gate + the condition-dropout table, baked in. So a bare
#   scripts/train/launch_vlm_cond.sh --mode full --train-mode lora
# is A1; add --reasoning-only --cond-dropout-table rv1 for the RO arm.
#
# Two modes:
#   --mode smoke  2xA100, 41 frames, 8 clips, save_steps 50 -> validates the DeepSpeed
#                 + connector + gated-branch + resume path end to end on existing caches.
#   --mode full   4xA100, 209 frames, ALL caches, save_steps 4000 -> the real run.
#
# Usage:
#   scripts/train/launch_vlm_cond.sh --mode {smoke|full} [opts]
#     --train-mode full|bridge|lora  trainable surface (default full; lora = rank-32
#                                DiT adapter @ lr 1e-4 + connector + branches)
#     --resume-mode bitexact|lora|off  how a preempted run resumes (default bitexact):
#                                bitexact = save/load trainable DeepSpeed state
#                                (exclude_frozen; bit-exact, no 30-80GB base blob);
#                                lora = adapter-only warm-start, fresh optimizer
#                                (LoRA-only); off = always restart from step 0.
#     --gpus N                   override A100 count
#     --num-latents N            connector output tokens (default 128)
#     --frames N                 num_frames cap override
#     --limit N                  metadata clip cap (0 = all)
#     --save-steps N             checkpoint cadence override
#     --zero-stage N             DeepSpeed ZeRO stage (default 2)
#     --metrics-every N          cadence of ALL instrumentation — geometry, dose,
#                                utilization (default 100; 0 = disable all instrumentation)
#     --reasoning-only           mask VLM features to reasoning (THINK) tokens only (tag -ro)
#     --cond-dropout-table NAME  condition-dropout table: default | rv1 | off (off = no
#                                dropout). ON by default. tag -<name> when not default.
#     --fixed-scale V            frozen per-block LayerScale gate constant (default 0.01;
#                                tag -fs<V> when != 0.01)
#     --src-dest PATH            PVC source-stage dir (default /outputs/think-gen-vlmcond-src)
#                                — override to isolate a run whose source differs from an
#                                in-flight run still importing think_gen from the PVC
#     --no-stage                 skip re-staging source to the PVC
#     --dry-run                  render + SERVER-validate only (runs admission webhooks, so it
#                                catches a Nautilus utilization/ratio rejection without launching)
set -euo pipefail

NS="svcl-self-improve"
MODE="full"
TRAIN_MODE="full"
GPUS="" NUM_LATENTS="128" FRAMES="" LIMIT="" SAVE_STEPS=""
GPU_TYPE="a100"          # a100 | h100 — selects per-product resource key, nodeAffinity product, priority class
ZERO_STAGE="2" METRICS_EVERY="100"
STAGE=1
DRY=""
STAGER="think-gen-mon"   # cheap no-GPU helper pod (k8s/pod-monitor.yaml; mounts /outputs)
SRC_DEST_ARG=""
CACHE_ROOT="/outputs/vbvr/vlm_cache/qwen3vl32b-endstate-100k"   # VLM feature caches (--cache-root)
RESUME_MODE="bitexact"   # bitexact | lora | off
LORA_RANK="32"
LORA_TARGET_MODULES="q,k,v,o,ffn.0,ffn.2"
# Arm knobs. The DEFAULT is the A1 recipe: anchor + angular disp + fixed-scale 0.01 +
# cond-dropout table baked ON. Only these three toggles distinguish arms.
COND_DROPOUT_TABLE="default"   # default | rv1 | off (off = no condition-dropout table)
REASONING_ONLY=0               # mask VLM features to reasoning (THINK) tokens only
FIXED_SCALE="0.01"             # frozen LayerScale gate constant (A1 default)
NAME_SUFFIX=""                 # extra tag appended to JOB_NAME + OUTPUT_PATH (e.g. probe20k)
                               # so a capped probe cannot collide with a later full run

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --train-mode) TRAIN_MODE="$2"; shift 2 ;;
    --resume-mode) RESUME_MODE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --gpu-type) GPU_TYPE="$2"; shift 2 ;;
    --num-latents) NUM_LATENTS="$2"; shift 2 ;;
    --frames) FRAMES="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --save-steps) SAVE_STEPS="$2"; shift 2 ;;
    --zero-stage) ZERO_STAGE="$2"; shift 2 ;;
    --metrics-every) METRICS_EVERY="$2"; shift 2 ;;
    --reasoning-only) REASONING_ONLY=1; shift ;;
    --cond-dropout-table) COND_DROPOUT_TABLE="$2"; shift 2 ;;
    --name-suffix) NAME_SUFFIX="$2"; shift 2 ;;
    --fixed-scale) FIXED_SCALE="$2"; shift 2 ;;
    --cache-root) CACHE_ROOT="$2"; shift 2 ;;
    --src-dest) SRC_DEST_ARG="$2"; shift 2 ;;
    --no-stage) STAGE=0; shift ;;
    # server-side, not client: the manifest is machine-rendered, so schema errors are unlikely,
    # whereas the failure that actually bites is the Nautilus admission webhook rejecting the Job
    # (account utilization, resource ratios). Only a server dry-run runs admission.
    --dry-run) DRY="--dry-run=server"; shift ;;
    -h|--help) sed -n '2,49p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

case "$RESUME_MODE" in
  bitexact|lora|off) : ;;
  *) echo "ERROR: --resume-mode must be bitexact|lora|off" >&2; exit 2 ;;
esac
case "$COND_DROPOUT_TABLE" in
  default|rv1|aligned|off) : ;;
  *) echo "ERROR: --cond-dropout-table must be default|rv1|aligned|off" >&2; exit 2 ;;
esac

# GPU target: the SINGLE place the H100/A100 rules live — per-product resource key, the exact
# nodeAffinity product, and the priority class. Two standing RULES enforced here:
#   1. priorityClassName=opportunistic is H100-ONLY (Nautilus gates general H100 use to it).
#      A100 (and anything else) stays priority-0 — empty @@PRIORITY@@. NEVER add a priority
#      class on any other GPU type or in any other manifest.
#   2. A100 targets NVIDIA-A100-SXM4-80GB ONLY (no PCIe; owner directive 2026-07-22).
# NO issue/reservation tolerations either way (policy) — targeting is by affinity only.
case "$GPU_TYPE" in
  a100) GPU_RESOURCE="nvidia.com/a100"; GPU_PRODUCT="NVIDIA-A100-SXM4-80GB"; PRIORITY="" ;;
  h100) GPU_RESOURCE="nvidia.com/h100"; GPU_PRODUCT="NVIDIA-H100-80GB-HBM3"; PRIORITY="priorityClassName: opportunistic" ;;
  *) echo "ERROR: --gpu-type must be a100|h100" >&2; exit 2 ;;
esac

# Trainable surface + matched LR per mode. LoRA uses lr 1e-4 (10x full-FT's 1e-5); the
# TAG keeps lora/full/bridge runs in separate job + output names.
case "$TRAIN_MODE" in
  full)   TRAINABLE_ARGS="--trainable_models dit"; LR="1e-5"; TAG="full" ;;
  bridge) TRAINABLE_ARGS="--trainable_models dit"; LR="1e-5"; TAG="bridge" ;;
  lora)   TRAINABLE_ARGS="--lora_base_model dit --lora_target_modules ${LORA_TARGET_MODULES} --lora_rank ${LORA_RANK}"; LR="1e-4"; TAG="lora" ;;
  *) echo "ERROR: --train-mode must be full|bridge|lora" >&2; exit 2 ;;
esac

# lora warm-start resume only makes sense for a LoRA run (the adapter IS the trainable
# surface); full/bridge must use bitexact (their "adapter" is the whole DiT).
if [ "$RESUME_MODE" = "lora" ] && [ "$TRAIN_MODE" != "lora" ]; then
  echo "ERROR: --resume-mode lora is LoRA-only; use --resume-mode bitexact for --train-mode $TRAIN_MODE" >&2
  exit 2
fi

# Baked A1 recipe -> EXTRA_ARGS: anchor losses + angular (normalized) dispersive term +
# frozen-gate, plus the cond-dropout table (unless 'off') and optional reasoning-only.
# Instrumentation is passed by the template (all four cadences = METRICS_EVERY), NOT here.
EXTRA_ARGS="--anchor --anchor_disp_normalize --fixed_scale ${FIXED_SCALE}"
if [ "$COND_DROPOUT_TABLE" != "off" ]; then
  EXTRA_ARGS="$EXTRA_ARGS --cond_dropout --cond_dropout_table ${COND_DROPOUT_TABLE}"
fi
if [ "$REASONING_ONLY" = 1 ]; then EXTRA_ARGS="$EXTRA_ARGS --reasoning_only"; fi

# TAG suffixes for the distinguishing knobs only, so job names / output dirs / metric
# files never collide across arms (A1 default -> just 'lora'/'full'; RO -> 'lora-ro-rv1').
if [ "$REASONING_ONLY" = 1 ]; then TAG="${TAG}-ro"; fi
if [ "$COND_DROPOUT_TABLE" != "default" ]; then TAG="${TAG}-${COND_DROPOUT_TABLE}"; fi
if [ "$FIXED_SCALE" != "0.01" ]; then TAG="${TAG}-fs${FIXED_SCALE//./p}"; fi
# A run-scoping suffix (e.g. a capped probe) so JOB_NAME + OUTPUT_PATH stay distinct from
# the same-arm full run (which reuses ${TAG} → the silent-resume footgun otherwise).
if [ -n "$NAME_SUFFIX" ]; then TAG="${TAG}-${NAME_SUFFIX}"; fi

case "$MODE" in
  smoke)
    JOB_NAME="wan-ti2v-5b-vlm-cond-${TAG}-smoke"
    : "${GPUS:=2}"; : "${FRAMES:=41}"; : "${LIMIT:=8}"; : "${SAVE_STEPS:=50}"
    VLM_METADATA_PATH="/outputs/vbvr/Wan2.2-TI2V-5B/metadata_vlm_smoke.csv"
    OUTPUT_PATH="/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-${TAG}-smoke"
    ;;
  full)
    JOB_NAME="wan-ti2v-5b-vlm-cond-${TAG}"
    : "${GPUS:=4}"; : "${FRAMES:=209}"; : "${LIMIT:=0}"; : "${SAVE_STEPS:=4000}"
    # Metadata content depends ONLY on (base, cache_root, limit) — not the arm/mode — so
    # share ONE canonical CSV across arms & runs (keyed by limit so a capped run can't
    # reuse the full one). The template reuses it if present, skipping the ~45-min cephfs
    # stat-scan; only the first cold run builds it.
    # The CSV maps video -> vlm_feature PATH, so it is only valid for the cache root it was
    # built from. Keying it by limit alone let a 32B run silently reuse an 8B-era CSV whose
    # paths point into a deleted directory, so fold the cache root's basename into the name.
    CR_TAG="$(basename "$CACHE_ROOT")"
    if [ "$LIMIT" = "0" ]; then MDNAME="metadata_vlm_full__${CR_TAG}"; else MDNAME="metadata_vlm_limit${LIMIT}__${CR_TAG}"; fi
    VLM_METADATA_PATH="/outputs/vbvr/Wan2.2-TI2V-5B/${MDNAME}.csv"
    OUTPUT_PATH="/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-${TAG}"
    ;;
  *) echo "ERROR: --mode must be smoke or full" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# Source-stage dir on the PVC. Default is the shared path; a concurrent run whose branch
# source differs (e.g. a reasoning-only arm launched while another run is still importing
# think_gen from the PVC) MUST override this via --src-dest so it does not overwrite the
# in-flight run's source (spawn DataLoader workers re-import from PYTHONPATH=$SRC/src at
# runtime). The template's SRC is filled from this.
SRC_DEST="${SRC_DEST_ARG:-/outputs/think-gen-vlmcond-src}"

if [ "$STAGE" = 1 ]; then
  echo "=== stage source -> PVC:$SRC_DEST (via $STAGER) ==="
  kubectl -n "$NS" exec "$STAGER" -- bash -lc "rm -rf $SRC_DEST && mkdir -p $SRC_DEST"
  tar -C "$ROOT" -cf - src scripts pyproject.toml \
    | kubectl -n "$NS" exec -i "$STAGER" -- tar -C "$SRC_DEST" -xf -
  echo "staged."
fi

echo "=== apply $JOB_NAME: mode=$MODE train-mode=$TRAIN_MODE resume=$RESUME_MODE lr=$LR gpu-type=$GPU_TYPE gpus=$GPUS frames=$FRAMES limit=$LIMIT N=$NUM_LATENTS save_steps=$SAVE_STEPS metrics_every=$METRICS_EVERY priority='$PRIORITY' extra_args='$EXTRA_ARGS' ==="
sed -e "s|@@JOB_NAME@@|$JOB_NAME|g" \
    -e "s|@@SRC_DEST@@|$SRC_DEST|g" \
    -e "s|@@RESUME_MODE@@|$RESUME_MODE|g" \
    -e "s|@@PRIORITY@@|$PRIORITY|g" \
    -e "s|@@GPU_RESOURCE@@|$GPU_RESOURCE|g" \
    -e "s|@@GPU_PRODUCT@@|$GPU_PRODUCT|g" \
    -e "s|@@NUM_GPUS@@|$GPUS|g" \
    -e "s|@@NUM_FRAMES@@|$FRAMES|g" \
    -e "s|@@META_LIMIT@@|$LIMIT|g" \
    -e "s|@@SAVE_STEPS@@|$SAVE_STEPS|g" \
    -e "s|@@VLM_TRAIN_MODE@@|$TRAIN_MODE|g" \
    -e "s|@@VLM_NUM_LATENTS@@|$NUM_LATENTS|g" \
    -e "s|@@ZERO_STAGE@@|$ZERO_STAGE|g" \
    -e "s|@@METRICS_EVERY@@|$METRICS_EVERY|g" \
    -e "s|@@VLM_METADATA_PATH@@|$VLM_METADATA_PATH|g" \
    -e "s|@@VLM_CACHE_ROOT@@|$CACHE_ROOT|g" \
    -e "s|@@OUTPUT_PATH@@|$OUTPUT_PATH|g" \
    -e "s|@@TRAINABLE_ARGS@@|$TRAINABLE_ARGS|g" \
    -e "s|@@LEARNING_RATE@@|$LR|g" \
    -e "s|@@EXTRA_ARGS@@|$EXTRA_ARGS|g" \
    "$ROOT/k8s/job-wan-ti2v-5b-vlm-cond.yaml" \
  | kubectl apply -n "$NS" $DRY -f -

if [ -z "$DRY" ]; then
  echo
  echo "Watch:    kubectl -n $NS get pods -l task=$JOB_NAME -o wide"
  echo "Logs:     kubectl -n $NS logs -l task=$JOB_NAME -f --tail=20"
  echo "Output:   $OUTPUT_PATH"
fi
