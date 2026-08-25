#!/usr/bin/env bash
# Launch a sharded native-resolution VBVR-Bench evaluation for any checkpoint
# (base / full-FT / LoRA) and score it -> mean_score. Renders the k8s templates
# (job-vbvr-eval-gen.yaml + job-vbvr-eval-score.yaml) and applies them. The score
# Job's initContainer waits for all gen shards to finish, so one invocation runs
# the whole gen->score pipeline.
#
# Prereqs (one-time): /outputs/vbvr-bench (the 500-sample bench), /outputs/models/
# Wan2.2-TI2V-5B (HF-prefetched weights), and /outputs/think-gen-src (this repo,
# staged via `git archive HEAD | kubectl exec ... tar -x`).
#
# Usage:
#   scripts/eval/launch_vbvr_eval.sh --name <run> [--dit PATH | --lora PATH] [opts]
#
#   --name NAME         Run id; outputs -> /outputs/eval/<NAME>/, score ->
#                       /outputs/eval/<NAME>.results.log. Must be DNS-1123
#                       (lowercase a-z 0-9 '-'), <= 40 chars. REQUIRED.
#   --dit PATH          Full-FT DiT checkpoint (.safetensors on the PVC). Replaces
#                       the base DiT. Mutually exclusive with --lora.
#   --lora PATH         LoRA adapter (.safetensors) fused onto the base DiT.
#   --lora-alpha A      LoRA merge strength (default 1.0).
#   --gpu-type TYPE     a6000 (default) | gpu48 | a100 | h100.
#                       gpu48 = L40/L40S (48 GB, generic `nvidia.com/gpu` key, 82 GPUs on
#                       21 nodes) — same offload path as a6000 but a much larger and
#                       separately-contended pool than `nvidia.com/rtxa6000` (58 GPUs).
#                       The 80 GB lanes (a100/h100) drop
#                       --offload entirely (the model stays GPU-resident -> much faster,
#                       and host RAM falls from 64Gi to 32Gi). a100 = priority 0, no
#                       priorityClassName, SXM4-80GB only, alveo.sdsu.edu excluded.
#                       h100 = nvidia.com/h100 + `priorityClassName: opportunistic`,
#                       which is the ONE lane permitted to use that class.
#   --prompt-map PATH   CSV (video,prompt) on the PVC overriding each sample's prompt.txt.
#                       Used by the oracle-plan ceiling to feed plan-augmented prompts to
#                       an already-trained checkpoint. Empty (default) = use prompt.txt.
#   --seed N            Generation seed (default 1 = the authors' protocol, and what
#                       every arm scored to date used). Vary this ONLY to measure the
#                       seed-noise floor: two runs of the same checkpoint on the same
#                       GPU type differing only in --seed bound how small an effect this
#                       bench can resolve at all. Never compare arms across seeds.
#   --shards N          Number of 1-GPU shards / Indexed-Job parallelism (default 8).
#   --max-pixels P      Resolution cap in pixels (default 0 = full native, up to
#                       1024^2 = authors' protocol). >0 lowers the score (deviation).
#   --gt-base PATH      Bench root (default /outputs/vbvr-bench).
#   --model-dir PATH    HF-prefetched weights dir (default /outputs/models/Wan2.2-TI2V-5B).
#   --max-wait SECONDS  Scorer's max wait for gen to finish (default 43200 = 12h).
#   --gen-only          Apply only the gen Job (skip scoring).
#   --score-only        Apply only the score Job (gen already ran / running).
#   --dry-run           Render + client-validate, do not apply.
#
# Examples:
#   # Base model, native, 8 shards (the leaderboard-protocol baseline):
#   scripts/eval/launch_vbvr_eval.sh --name ti2v5b-base-native
#   # A full-FT checkpoint:
#   scripts/eval/launch_vbvr_eval.sh --name ti2v5b-ft-step5000 \
#       --dit /outputs/checkpoints/wan22-ti2v5b-vbvr-100k/epoch-1.safetensors
#   # A LoRA checkpoint:
#   scripts/eval/launch_vbvr_eval.sh --name ti2v5b-lora-step2000 \
#       --lora /outputs/checkpoints/wan22-ti2v5b-vbvr-100k-lora/step-2000.safetensors
set -euo pipefail

RUN_NAME=""
DIT_PATH=""
LORA_PATH=""
LORA_ALPHA="1.0"
NUM_SHARDS="8"
SEED="1"
MAX_PIXELS="0"
GT_BASE="/outputs/vbvr-bench"
MODEL_DIR="/outputs/models/Wan2.2-TI2V-5B"
MAX_WAIT_SECONDS="43200"
MODE="all"     # all | gen | score
DRY_RUN=""
NS="svcl-self-improve"
GPU_TYPE="a6000"
PROMPT_MAP=""

while [ $# -gt 0 ]; do
  case "$1" in
    --name) RUN_NAME="$2"; shift 2 ;;
    --dit) DIT_PATH="$2"; shift 2 ;;
    --lora) LORA_PATH="$2"; shift 2 ;;
    --lora-alpha) LORA_ALPHA="$2"; shift 2 ;;
    --shards) NUM_SHARDS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-pixels) MAX_PIXELS="$2"; shift 2 ;;
    --gt-base) GT_BASE="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --max-wait) MAX_WAIT_SECONDS="$2"; shift 2 ;;
    --gpu-type) GPU_TYPE="$2"; shift 2 ;;
    --prompt-map) PROMPT_MAP="$2"; shift 2 ;;
    --gen-only) MODE="gen"; shift ;;
    --score-only) MODE="score"; shift ;;
    --dry-run) DRY_RUN="--dry-run=client"; shift ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done

[ -n "$RUN_NAME" ] || { echo "ERROR: --name is required" >&2; exit 2; }
if ! printf '%s' "$RUN_NAME" | grep -Eq '^[a-z0-9]([a-z0-9-]*[a-z0-9])?$'; then
  echo "ERROR: --name must be DNS-1123 (lowercase a-z 0-9 '-')" >&2; exit 2
fi
[ "${#RUN_NAME}" -le 40 ] || { echo "ERROR: --name too long (<=40 chars)" >&2; exit 2; }
if [ -n "$DIT_PATH" ] && [ -n "$LORA_PATH" ]; then
  echo "ERROR: --dit and --lora are mutually exclusive" >&2; exit 2
fi
if ! printf '%s' "$SEED" | grep -Eq '^[0-9]+$'; then
  echo "ERROR: --seed must be a non-negative integer (got '$SEED')" >&2; exit 2
fi

K8S_DIR="$(cd "$(dirname "$0")/../../k8s" && pwd)"
case "$GPU_TYPE" in
  a6000) GEN_TMPL="$K8S_DIR/job-vbvr-eval-gen.yaml" ;;
  gpu48) GEN_TMPL="$K8S_DIR/job-vbvr-eval-gen-gpu48.yaml" ;;
  a100)  GEN_TMPL="$K8S_DIR/job-vbvr-eval-gen-a100.yaml" ;;
  h100)  GEN_TMPL="$K8S_DIR/job-vbvr-eval-gen-h100.yaml" ;;
  *) echo "ERROR: --gpu-type must be a6000, gpu48, a100 or h100 (got '$GPU_TYPE')" >&2; exit 2 ;;
esac
SCORE_TMPL="$K8S_DIR/job-vbvr-eval-score.yaml"

render() {
  sed -e "s|@@RUN_NAME@@|$RUN_NAME|g" \
      -e "s|@@PROMPT_MAP@@|$PROMPT_MAP|g" \
      -e "s|@@NUM_SHARDS@@|$NUM_SHARDS|g" \
      -e "s|@@SEED@@|$SEED|g" \
      -e "s|@@DIT_PATH@@|$DIT_PATH|g" \
      -e "s|@@LORA_PATH@@|$LORA_PATH|g" \
      -e "s|@@LORA_ALPHA@@|$LORA_ALPHA|g" \
      -e "s|@@MAX_PIXELS@@|$MAX_PIXELS|g" \
      -e "s|@@GT_BASE@@|$GT_BASE|g" \
      -e "s|@@MODEL_DIR@@|$MODEL_DIR|g" \
      -e "s|@@MAX_WAIT_SECONDS@@|$MAX_WAIT_SECONDS|g" \
      "$1"
}

apply() {
  local tmpl="$1" what="$2"
  echo "=== $what (run='$RUN_NAME', gpu=$GPU_TYPE, shards=$NUM_SHARDS, seed=$SEED, max_pixels=$MAX_PIXELS, dit='${DIT_PATH:-BASE}', lora='${LORA_PATH:-none}', prompt_map='${PROMPT_MAP:-none}') ==="
  # A surviving @@TOKEN@@ has already cost this project a run: an unsubstituted flag
  # renders as a literal and argparse either dies or -- worse -- silently takes a
  # duplicate flag's LAST value, which once produced a BLIND arm labelled `oracle`.
  # Fail before apply, not after 8 shards of GPU.
  # Comment lines are skipped: every template's header says "the @@TOKEN@@ placeholders
  # must be substituted", and that documentation is not a defect.
  local rendered leftover
  rendered="$(render "$tmpl")"
  # `|| true` is load-bearing: a clean render makes `grep -o` exit 1, and under
  # `set -euo pipefail` that aborts the launcher on the SUCCESS path -- i.e. the guard
  # would silently stop every eval from ever being applied.
  leftover="$(printf '%s' "$rendered" | grep -v '^[[:space:]]*#' | grep -o '@@[A-Z_]*@@' | sort -u | tr '\n' ' ' || true)"
  [ -z "$leftover" ] || { echo "ERROR: unsubstituted placeholders in $tmpl: $leftover" >&2; exit 3; }
  printf '%s' "$rendered" | kubectl apply -n "$NS" $DRY_RUN -f -
}

case "$MODE" in
  all)   apply "$GEN_TMPL" "generation"; apply "$SCORE_TMPL" "scoring (waits for gen)" ;;
  gen)   apply "$GEN_TMPL" "generation" ;;
  score) apply "$SCORE_TMPL" "scoring (waits for gen)" ;;
esac

if [ -z "$DRY_RUN" ]; then
  echo
  echo "Launched. Watch:    kubectl get pods -n $NS -l run=$RUN_NAME -o wide"
  echo "Gen progress:       kubectl logs -n $NS -l run=$RUN_NAME,task=vbvr-eval-gen --tail=5 --prefix"
  echo "Result (when done): /outputs/eval/$RUN_NAME.results.log"
fi
