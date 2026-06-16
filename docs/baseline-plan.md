# VBVR baseline plan — Wan2.2-TI2V-5B full-FT (decided 2026-06-16)

**Goal:** a *measured* VBVR-Bench baseline for Wan2.2-TI2V-5B — both the
**zero-shot base** score and the **fine-tuned** score — while proving the
data → train → eval pipeline works end-to-end on 4×A100-80GB.

**Setup:** DiffSynth-Studio, full FT of the `dit` (DeepSpeed ZeRO-3, 4×A100,
`priorityClassName: opportunistic`). Conditioning = image+text→video
(`input_image` = VBVR first frame, `video` = ground-truth clip, `prompt` =
instruction). **Metric = VBVR-Bench `mean_score`** (In-Domain / Out-of-Domain /
Overall) via VBVR-EvalKit. Reference comparator: VBVR-Wan2.2 (A14B) = 0.685.

## Phases

### Phase 0 — Infra (one-time, needs go-ahead; consumes cluster)
- `kubectl apply -f k8s/pvc.yaml` (think-gen-outputs-pvc, 2 TB rook-cephfs).
- `kubectl apply -f k8s/jupyter-dev.yaml`; wait Ready → confirms opportunistic
  A100 scheduling actually works.

### Phase 1 — Smoke (de-risk the pipeline cheaply)
- Run `k8s/job-wan-1p3b-smoke.yaml` (Wan2.1-T2V-1.3B full-FT on DiffSynth's
  example data, 2×A100, ZeRO-3).
- Success = job completes + checkpoint on PVC. **Capture the example
  `metadata.csv` header from the log** → confirm `think_gen.data.DiffSynthLayout`
  column names + `--data_file_keys` (the one still-unverified format detail).

### Phase 2 — VBVR data prep (on the helper pod)
- Download `Video-Reason/VBVR-Dataset` (HF) → `/outputs/vbvr` (parquet + tar;
  large — pull an **initial subset** of tasks first).
- Materialize per-sample media (`first_frame.png`, `ground_truth.mp4`) from the
  tar archives onto the PVC.
- `prepare_vbvr.py --mode ti2v` → `/outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv`
  (`input_image,video,prompt`). Start at ~10–50K samples (the paper shows
  scaling 0→500K; validate the loop on a subset, then scale if promising).
- Obtain **VBVR-Bench** (the 50 In-Domain + 50 Out-of-Domain reserved eval
  tasks) — separate from the train set, via VBVR-EvalKit / HF.

### Phase 3 — Base-model eval (the reference point)
- Generate videos with the **un-fine-tuned** TI2V-5B on VBVR-Bench (ID_50 +
  OOD_50) via DiffSynth inference, then run VBVR-EvalKit → **base mean_score**
  (the "0K" anchor; expect low).

### Phase 4 — Fine-tune (the baseline run)
- `kubectl apply -f k8s/job-wan-ti2v-5b-baseline.yaml` (TI2V-5B full-FT, 4×A100,
  ZeRO-3, on the VBVR subset). Checkpoint frequently (preemptible). **Record
  real training VRAM + throughput** (our numbers so far are inference-only).

### Phase 5 — Eval + report
- Generate on VBVR-Bench with the fine-tuned checkpoint → VBVR-EvalKit →
  **mean_score** (ID / OOD / Overall).
- Log to `experiments.md`: base vs fine-tuned mean_score, config, artifacts
  (PVC path, wandb, k8s YAML, commit). Contextualize against A14B = 0.685.

## Still-to-build (code; build after Phase 1 confirms formats on-pod)
- `scripts/data/download_vbvr.py` — HF snapshot + tar→disk materialization.
- `scripts/eval/run_vbvr_bench.py` + `k8s/job-vbvr-eval.yaml` — batch-generate
  on VBVR-Bench from (image, prompt) pairs + invoke VBVR-EvalKit.
- Confirm DiffSynth's TI2V-5B **inference** CLI for batch I2V generation.

## Open items / risks
- Exact VBVR tar→disk layout — confirm on the helper pod.
- VBVR-Bench access + EvalKit input dir structure (`In-Domain_50/`,
  `Out-of-Domain_50/`).
- TI2V-5B full-FT VRAM on 4×A100 (only inference figures so far) — measure on
  the smoke/baseline runs.
- A subset-trained baseline won't equal the paper's 500K-trained number —
  report it honestly as a *subset* baseline; scale data if the loop is healthy.
