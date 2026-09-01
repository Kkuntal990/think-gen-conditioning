#!/usr/bin/env bash
# Adaptive health watcher for the think-gen WAN training Job on Nautilus.
#
# Polls the training pod at a FAST cadence until the run is "smooth" (training is
# stepping AND a checkpoint exists), then a SLOW cadence. Appends one status line
# per cycle to STATUS_LOG and stays silent otherwise. EXITS (non-zero) the moment
# it detects a problem it cannot ignore — under Claude Code's background-task
# model that re-invokes the agent, which then runs the recovery procedure in
# `.claude/skills/monitor-think-gen-training/SKILL.md` (diagnose -> fix ->
# redeploy from the latest checkpoint via the clean-resume patch).
#
# It does NOT auto-redeploy: recovery needs diagnosis, so escalation goes to the
# agent. Healthy cycles never bother the user.
#
# Usage (env-overridable):
#   NS, JOB, LBL, OUTPUT_PATH, TOTAL_STEPS, FAST_INTERVAL, SLOW_INTERVAL,
#   FAST_CHECKS, STALL_STRIKES, STATUS_LOG
#   scripts/monitor/watch_training.sh
set -u

NS="${NS:-svcl-self-improve}"
JOB="${JOB:-wan-ti2v-5b-baseline}"
LBL="${LBL:-task=wan-ti2v-5b-baseline}"
OUTPUT_PATH="${OUTPUT_PATH:-/outputs/checkpoints/wan22-ti2v5b-vbvr-100k}"
TOTAL_STEPS="${TOTAL_STEPS:-25000}"
FAST_INTERVAL="${FAST_INTERVAL:-300}"     # 5 min while ramping up
SLOW_INTERVAL="${SLOW_INTERVAL:-1800}"    # 30 min once smooth
FAST_CHECKS="${FAST_CHECKS:-3}"           # min fast cycles before allowing slow
STALL_STRIKES="${STALL_STRIKES:-2}"       # consecutive frozen-step cycles -> stall
SETUP_BUDGET_S="${SETUP_BUDGET_S:-2400}"  # 40 min: pip install + stage 100k + model load
                                          # + (on a RESUME) the ~89GB accelerate_state load
                                          # from cephfs — much longer than a fresh start.
PENDING_BUDGET_S="${PENDING_BUDGET_S:-2700}"  # 45 min: opportunistic 4xA100 can queue
STATUS_LOG="${STATUS_LOG:-/tmp/think-gen-train-status.log}"
# AUTO_REDEPLOY=1 -> when the Job's backoffLimit is EXHAUSTED (it gave up), delete+apply
# the Job so the clean-resume patch reloads the latest checkpoint (gap-free resume). This
# is the only failure class that auto-redeploy is safe for: K8s already auto-recreates the
# pod within backoffLimit (clean-resume self-heals each preemption), and genuine code bugs
# (Traceback/OOM/NCCL/...) escalate via the fatal-pattern grep BEFORE reaching here, so we
# never loop a deterministic bug. MAX_REDEPLOYS caps it as a final backstop.
AUTO_REDEPLOY="${AUTO_REDEPLOY:-0}"
MAX_REDEPLOYS="${MAX_REDEPLOYS:-3}"
# Repo-relative so a checkout move or repo rename cannot break it (this file lives at
# scripts/monitor/, so the repo root is two levels up).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOB_YAML="${JOB_YAML:-$REPO_ROOT/k8s/job-wan-ti2v-5b-baseline.yaml}"

backoff_limit="$(kubectl get job "$JOB" -n "$NS" -o jsonpath='{.spec.backoffLimit}' 2>/dev/null || echo '')"
prev_step=-1 ; stall=0 ; smooth=0 ; cycle=0 ; prev_pod="" ; perf_done=0 ; redeploy_count=0 ; start_ts="$(date +%s 2>/dev/null || echo 0)"

esc () { echo "ESCALATE[$JOB]: $1" | tee -a "$STATUS_LOG" ; echo "--- recent logs ---" ; kubectl logs -n "$NS" -l "$LBL" --tail=40 2>/dev/null | grep -ivE 'already satisfied' | tail -30 ; exit 1 ; }

# Autonomous recovery: delete+apply the Job so clean-resume loads the latest checkpoint.
# Resets per-run state so the next cycles re-evaluate the fresh pod from scratch.
redeploy () {
  redeploy_count=$((redeploy_count+1))
  echo "AUTO-REDEPLOY[$JOB] #$redeploy_count/$MAX_REDEPLOYS: $1 — delete+apply (clean-resume reloads latest checkpoint)" | tee -a "$STATUS_LOG"
  kubectl delete job "$JOB" -n "$NS" --ignore-not-found 2>&1 | tee -a "$STATUS_LOG"
  sleep 5
  kubectl apply -f "$JOB_YAML" 2>&1 | tee -a "$STATUS_LOG"
  prev_step=-1 ; stall=0 ; smooth=0 ; prev_pod="" ; perf_done=0 ; start_ts="$(date +%s 2>/dev/null || echo 0)"
}

echo "=== watch_training armed $(date -u 2>/dev/null) job=$JOB out=$OUTPUT_PATH fast=${FAST_INTERVAL}s slow=${SLOW_INTERVAL}s ===" | tee -a "$STATUS_LOG"

while : ; do
  cycle=$((cycle+1))
  pod="$(kubectl get pods -n "$NS" -l "$LBL" --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}' 2>/dev/null)"
  if [ -z "$pod" ]; then
    # No pod: either the Job finished or it cannot schedule. Check job status.
    jc="$(kubectl get job "$JOB" -n "$NS" -o jsonpath='{.status.conditions[*].type}' 2>/dev/null)"
    case "$jc" in *Complete*) echo "[$cycle] job Complete (no pod)" | tee -a "$STATUS_LOG"; exit 0;; esac
    esc "no pod for job (conditions='$jc') — job missing or unschedulable"
  fi
  if [ "$pod" != "$prev_pod" ] && [ -n "$prev_pod" ]; then
    # Natural pod change (backoffLimit recreate / preemption / node failure): reset the
    # per-pod setup timer + step/smooth state so SETUP_BUDGET_S applies to THIS pod's
    # setup, not cumulative watcher uptime (otherwise a mid-watch restart false-escalates
    # "no step after Ns" even though the new pod is still legitimately staging/loading).
    echo "[$cycle] NOTE pod changed $prev_pod -> $pod (restart/preemption); reset setup timer, verifying resume" | tee -a "$STATUS_LOG"
    start_ts="$(date +%s 2>/dev/null || echo 0)" ; prev_step=-1 ; stall=0 ; smooth=0 ; perf_done=0
  fi
  prev_pod="$pod"

  phase="$(kubectl get pod "$pod" -n "$NS" -o jsonpath='{.status.phase}' 2>/dev/null)"
  waiting="$(kubectl get pod "$pod" -n "$NS" -o jsonpath='{.status.containerStatuses[0].state.waiting.reason}' 2>/dev/null)"
  jobfailed="$(kubectl get job "$JOB" -n "$NS" -o jsonpath='{.status.failed}' 2>/dev/null || echo 0)"
  logs="$(kubectl logs "$pod" -n "$NS" --tail=400 2>/dev/null)"

  # tqdm bar "N/<total> [" — match any total (count shifts if clips are dropped).
  step="$(printf '%s' "$logs" | grep -oE '[0-9]+/[0-9]{3,} \[' | tail -1 | grep -oE '^[0-9]+')"
  staged="$(printf '%s' "$logs" | grep -oE 'staged [0-9]+ / [0-9]+ clips' | tail -1)"
  loss="$(printf '%s' "$logs" | grep -oiE 'loss[=:[:space:]]+[0-9.eE+-]+' | tail -1)"
  ckpts="$(kubectl exec "$pod" -n "$NS" -- bash -c "ls $OUTPUT_PATH/*.safetensors 2>/dev/null | wc -l" 2>/dev/null | tr -d '[:space:]')"
  [ -z "$ckpts" ] && ckpts="?"
  elapsed=$(( $(date +%s 2>/dev/null || echo 0) - start_ts ))

  # --- hard failures ---
  case "$waiting" in *CrashLoopBackOff*|*ImagePull*|*ErrImage*) esc "container waiting=$waiting";; esac
  # Drop benign torchrun WARNING lines first (e.g. "W0619 ... torch/distributed/
  # run.py:779] Setting OMP_NUM_THREADS ...") so they don't trip the error grep.
  # Match only genuine fatal patterns (NOT a bare "torch.distributed" substring).
  if printf '%s' "$logs" | grep -vE '^[WI][0-9]{4} |run\.py:[0-9]+\]|WARNING|warnings\.warn' \
     | grep -qiE 'Traceback \(most recent|CUDA out of memory|RuntimeError|NCCL (error|.*unhandled|.*timeout|.*remote process)|ProcessGroupNCCL|staging incomplete|load_state failed|AssertionError'; then
    # NOTE: 'Killing subprocess'/'terminate called' were dropped — they are benign
    # teardown noise on preemption/SIGTERM and would false-escalate, defeating the
    # backoffLimit + clean-resume auto-resume. Genuine bugs still match above.
    esc "fatal pattern in logs"
  fi
  if printf '%s' "$logs" | grep -qiE 'loss[=:[:space:]]+(nan|inf)'; then esc "loss is NaN/Inf"; fi
  if [ "$phase" = "Failed" ]; then
    if [ -n "$backoff_limit" ] && [ "${jobfailed:-0}" -ge "$backoff_limit" ] 2>/dev/null; then
      if [ "$AUTO_REDEPLOY" = "1" ] && [ "$redeploy_count" -lt "$MAX_REDEPLOYS" ]; then
        redeploy "pod Failed and job.failed=$jobfailed >= backoffLimit=$backoff_limit (retries exhausted)"
        sleep "$FAST_INTERVAL" ; continue
      fi
      esc "pod Failed and job.failed=$jobfailed >= backoffLimit=$backoff_limit (retries exhausted; AUTO_REDEPLOY=$AUTO_REDEPLOY count=$redeploy_count/$MAX_REDEPLOYS)"
    fi
    echo "[$cycle] pod Failed (job.failed=$jobfailed/<=$backoff_limit) — backoffLimit will recreate; watching new pod" | tee -a "$STATUS_LOG"
  fi
  if [ "$phase" = "Succeeded" ]; then echo "[$cycle] TRAINING COMPLETE (pod Succeeded). ckpts=$ckpts" | tee -a "$STATUS_LOG"; exit 0; fi
  if [ "$phase" = "Pending" ] && [ "$elapsed" -gt "$PENDING_BUDGET_S" ]; then esc "pod Pending > $((PENDING_BUDGET_S/60)) min (cannot schedule 4xA100 at priority 0)"; fi

  # --- progress / stall ---
  status="phase=$phase staged='${staged:-no}' step=${step:-none}/$TOTAL_STEPS ckpts=$ckpts ${loss:+$loss}"
  if [ -n "$step" ]; then
    if [ "$step" -gt "$prev_step" ] 2>/dev/null; then stall=0; else stall=$((stall+1)); fi
    prev_step="$step"
    # One-time GPU perf snapshot the first time we observe a real step (folds in
    # the old separate perf-probe): throughput + per-second util/VRAM for 8s.
    if [ "$perf_done" = "0" ]; then
      perf_done=1
      echo "[$cycle] --- PERF SNAPSHOT (first observed step) ---" | tee -a "$STATUS_LOG"
      printf '%s' "$logs" | grep -oE '[0-9]+/[0-9]{3,} \[[^]]*\]' | tail -1 | sed 's/^/  throughput: /' | tee -a "$STATUS_LOG"
      kubectl exec "$pod" -n "$NS" -- nvidia-smi dmon -s um -c 8 -d 1 2>/dev/null | tee -a "$STATUS_LOG"
    fi
    if [ "$stall" -ge "$STALL_STRIKES" ]; then esc "training STALLED: step frozen at $step across $stall cycles (cephfs D-state wedge?)"; fi
    # smooth = stepping AND >=1 checkpoint written
    [ "$ckpts" != "?" ] && [ "${ckpts:-0}" -ge 1 ] 2>/dev/null && smooth=1
  else
    # still in setup/staging: only a hard error or budget overrun escalates
    if [ "$elapsed" -gt "$SETUP_BUDGET_S" ] && [ "$phase" = "Running" ]; then esc "no training step after ${elapsed}s (setup/stage budget ${SETUP_BUDGET_S}s exceeded)"; fi
  fi

  ts="$(date -u '+%H:%M:%S' 2>/dev/null || echo '?')"
  echo "[$cycle $ts ~$((elapsed/60))m] $status smooth=$smooth stall=$stall pod=$pod" | tee -a "$STATUS_LOG"

  if [ "$smooth" = "1" ] && [ "$cycle" -ge "$FAST_CHECKS" ]; then sleep "$SLOW_INTERVAL"; else sleep "$FAST_INTERVAL"; fi
done
