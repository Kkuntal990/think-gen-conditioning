#!/usr/bin/env bash
# Launch the decodability-probe v2 re-cache + probe Jobs (A6000 lane).
#
# Three approaches, each its OWN Job / cache-root / out-dir, run in PARALLEL:
#   endstate         ENDSTATE prompt, 1 frame (committed final-frame answer)
#   vlwm             VLWM world-model rollout prompt, 1 frame
#   observed_motion  ThinkJEPA multi-frame CEILING (sees the FUTURE video; NOT
#                    deployable) — @@NUM_FRAMES@@ frames spanning the GT clip
#   delta            DELTA prompt, 1 frame (DEPLOYABLE; asks for the CHANGE first->final,
#                    not the absolute end-state — the methodology fix for the delta target)
#   diff_ceiling     image-difference CEILING, 2 frames [first, final] (sees the FUTURE;
#                    NOT deployable) — the IDP protocol VLMs demonstrably CAN do
#
# Each Job is fully self-contained: it selects the SAME deterministic 100-clip subset,
# extracts its cache in the bench <split>/<task>/<idx>/ground_truth.pt layout, subsets
# the cached 500-clip targets (NO re-encode), then runs run_all.py + lever_a_sweep.py
# and writes report.md/results.json to its out-dir.
#
# Source is staged to the PVC (isolated dir, NOT the training src) via a running pod
# that mounts /outputs (default: the cheap monitor pod think-gen-mon).
#
# Usage: experiments/decodability_probe_v2/launch_decode_probe_v2.sh \
#            [--approach all|endstate|vlwm|observed_motion] [--gpu rtxa6000] \
#            [--stage-pod NAME] [--no-stage] [--overwrite] [--dry-run]
set -euo pipefail

NS="svcl-self-improve"
GPU="rtxa6000"                     # A6000 lane ONLY (48GB); resource key nvidia.com/rtxa6000
APPROACH="all"
MODEL_ID="Qwen/Qwen3-VL-8B-Thinking"
TAP_POLICY="multi_with_final"     # matches the original qwen3vl8b-planning bench cache
THINKING_BUDGET="512"             # force </think> so the committed ANSWER span is emitted
# v2 pre-registered PRIMARY span: the COMMITTED ANSWER span (post-</think>), NOT free-form
# thinking — that is the entire ENDSTATE/VLWM hypothesis (Envision/VLWM/PromptEOL). This is
# threaded into run_all (--primary-variant) and lever_a (--primary-region) so the headline
# verdict + label-shuffle null + MLP-selectivity check all key on the answer span.
PRIMARY_SPAN="reasoning_answer"
PREFILL_TOKENS="16"; POSTGEN_TOKENS="768"
SRC_DEST="/outputs/decode-probe-v2-src"          # isolated; NEVER the training src
SRC_TARGETS_DIR="/outputs/analysis/decodability_probe"   # the cached 500-clip targets
CACHE_BASE="/outputs/vbvr-bench/vlm_cache"
OUT_BASE="/outputs/analysis/decodability_probe_v2"
STAGE=1; DRY=""; STAGE_POD=""; EXTRA_ARGS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --approach) APPROACH="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --model) MODEL_ID="$2"; shift 2 ;;
    --tap-policy) TAP_POLICY="$2"; shift 2 ;;
    --thinking-budget) THINKING_BUDGET="$2"; shift 2 ;;
    --stage-pod) STAGE_POD="$2"; shift 2 ;;
    --no-stage) STAGE=0; shift ;;
    --overwrite) EXTRA_ARGS="--overwrite"; shift ;;
    --dry-run) DRY="--dry-run=client"; shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown arg '$1'" >&2; exit 2 ;;
  esac
done
# GPU lane. rtxa6000 (48GB, priority-0) default; h100 (80GB) is the documented exception lane:
# priorityClassName: opportunistic (H100-ONLY rule) + NVIDIA-H100-80GB-HBM3 nodeAffinity +
# nvidia.com/h100 key. A100 stays unsupported here (needs SXM4-80GB affinity + nvidia.com/gpu
# key). NO issue/reservation tolerations (policy).
case "$GPU" in
  rtxa6000) GPU_PRODUCT="NVIDIA-RTX-A6000";      PRIORITY="" ;;
  h100)     GPU_PRODUCT="NVIDIA-H100-80GB-HBM3"; PRIORITY="priorityClassName: opportunistic" ;;
  *) echo "ERROR: --gpu must be rtxa6000 or h100" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TEMPLATE="$ROOT/k8s/job-decode-probe-v2.yaml"

# ---- stage source to the PVC (isolated dir) via a running /outputs pod --------- #
if [ "$STAGE" = 1 ] && [ -z "$DRY" ]; then
  POD="$STAGE_POD"; CTR=""
  if [ -z "$POD" ]; then
    if kubectl -n "$NS" get pod think-gen-mon -o name >/dev/null 2>&1; then
      POD="think-gen-mon"; CTR="-c mon"
    else
      POD=$(kubectl -n "$NS" get pods -l task=development \
        --field-selector=status.phase=Running -o name 2>/dev/null | head -1 | sed 's#pod/##')
    fi
  fi
  [ -n "$POD" ] || { echo "ERROR: no running /outputs pod to stage through; start k8s/pod-monitor.yaml or pass --stage-pod" >&2; exit 2; }
  echo "=== stage source -> PVC:$SRC_DEST (via $POD) ==="
  kubectl -n "$NS" exec $CTR "$POD" -- mkdir -p "$SRC_DEST"
  tar -C "$ROOT" -cf - scripts src/think_gen experiments/decodability_probe experiments/decodability_probe_v2 \
    | kubectl -n "$NS" exec -i $CTR "$POD" -- tar -C "$SRC_DEST" -xf -
  echo "staged."
fi

render_and_apply() {
  local name="$1" variant="$2" frames="$3" fmaxside="$4" gpumem="$5" maxnew="$6" maxlen="$7" batch="$8"
  local cache_root="$CACHE_BASE/qwen3vl8b-${9}"
  local out_dir="$OUT_BASE/${10}"
  echo "=== apply job=$name variant=$variant frames=$frames cache=$cache_root out=$out_dir ==="
  sed -e "s|@@JOB_NAME@@|$name|g" -e "s|@@GPU@@|$GPU|g" \
      -e "s|@@PRIORITY@@|$PRIORITY|g" -e "s|@@GPU_PRODUCT@@|$GPU_PRODUCT|g" \
      -e "s|@@SRC_DEST@@|$SRC_DEST|g" -e "s|@@SRC_TARGETS_DIR@@|$SRC_TARGETS_DIR|g" \
      -e "s|@@CACHE_ROOT@@|$cache_root|g" -e "s|@@OUT_DIR@@|$out_dir|g" \
      -e "s|@@PROMPT_VARIANT@@|$variant|g" -e "s|@@NUM_FRAMES@@|$frames|g" \
      -e "s|@@FRAME_MAX_SIDE@@|$fmaxside|g" -e "s|@@MODEL_ID@@|$MODEL_ID|g" \
      -e "s|@@TAP_POLICY@@|$TAP_POLICY|g" -e "s|@@MAX_NEW_TOKENS@@|$maxnew|g" \
      -e "s|@@PREFILL_TOKENS@@|$PREFILL_TOKENS|g" -e "s|@@POSTGEN_TOKENS@@|$POSTGEN_TOKENS|g" \
      -e "s|@@THINKING_BUDGET@@|$THINKING_BUDGET|g" -e "s|@@BATCH@@|$batch|g" \
      -e "s|@@VLLM_GPU_MEM@@|$gpumem|g" -e "s|@@MAX_MODEL_LEN@@|$maxlen|g" \
      -e "s|@@PRIMARY_SPAN@@|$PRIMARY_SPAN|g" \
      -e "s|@@EXTRA_ARGS@@|$EXTRA_ARGS|g" \
      "$TEMPLATE" | kubectl apply -n "$NS" $DRY -f -
}

#                 job-name        variant           frames fmax gpumem maxnew maxlen batch cache-suffix    out-subdir
run_endstate() { render_and_apply "dpv2-endstate"   "endstate"        1   384  0.55  3072  5120  16 "endstate"    "endstate"; }
run_vlwm()     { render_and_apply "dpv2-vlwm"       "vlwm"            1   384  0.55  3072  5120  16 "vlwm"        "vlwm"; }
# CEILING: multi-frame sees the FUTURE. Fewer, downscaled frames + lower vLLM mem +
# larger max-model-len (image tokens grow the prompt) + smaller batch (re-encode memory).
run_obsmotion(){ render_and_apply "dpv2-obsmotion"  "observed_motion" 6   384  0.45  3072  6144   8 "obsmotion"   "observed_motion"; }
# DELTA: deployable 1-frame, asks for the CHANGE (methodology fix). Same budget as endstate.
run_delta()    { render_and_apply "dpv2-delta"      "delta"           1   384  0.55  3072  5120  16 "delta"       "delta"; }
# DIFF_CEILING: 2 frames [first, final] -> image-difference. Two images grow the prompt
# vs single-frame, so bump max-model-len + drop vLLM mem/batch like the obsmotion ceiling.
run_diffceil() { render_and_apply "dpv2-diffceil"   "diff_ceiling"    2   384  0.50  3072  6144  12 "diffceil"    "diff_ceiling"; }

case "$APPROACH" in
  all)             run_endstate; run_vlwm; run_obsmotion ;;
  endstate)        run_endstate ;;
  vlwm)            run_vlwm ;;
  observed_motion) run_obsmotion ;;
  delta)           run_delta ;;
  diff_ceiling)    run_diffceil ;;
  delta_pair)      run_delta; run_diffceil ;;
  *) echo "ERROR: --approach all|endstate|vlwm|observed_motion|delta|diff_ceiling|delta_pair" >&2; exit 2 ;;
esac

if [ -z "$DRY" ]; then
  echo
  echo "Watch:    kubectl -n $NS get pods -l task=decode-probe-v2 -o wide"
  echo "Progress: kubectl -n $NS logs -l task=decode-probe-v2 --tail=5 --prefix"
  echo "Reports:  $OUT_BASE/{endstate,vlwm,observed_motion}/{report.md,results.json,lever_a_report.md}"
fi
