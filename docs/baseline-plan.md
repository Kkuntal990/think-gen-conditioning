# VBVR baseline plan — Wan2.2-TI2V-5B full-FT (decided 2026-06-16)

**Goal:** a *measured* VBVR-Bench baseline for Wan2.2-TI2V-5B — both the
**zero-shot base** score and the **fine-tuned** score — while proving the
data → train → eval pipeline works end-to-end.

**Setup:** DiffSynth-Studio, full FT of the `dit` (DeepSpeed ZeRO-3, 4×A100-80GB
for training; **priority 0 / no `priorityClassName`** — the `a100-limit` quota gives
priority-0 pods ≤8 A100 and is far less preemptible than opportunistic). Conditioning = image+text →
video — `--extra_inputs input_image` auto-derives the conditioning image from
the **video's first frame**, so the metadata is just `video,prompt`.
**Metric = VBVR-Bench `mean_score`** (In-Domain / Out-of-Domain / Overall) via
VBVR-EvalKit. Reference comparator: VBVR-Wan2.2 (A14B) = 0.685.

## Status (2026-06-20): Phases 0–5 DONE — baseline measured

> **Baseline complete.** Wan2.2-TI2V-5B on the balanced 100k VBVR (1 epoch), native-res
> VBVR-Bench `mean_score`: **base 0.2955 → full-FT (step-24990) 0.5636 → LoRA r32 0.5704**
> (Overall; +90.7% / +93.0% over base). **LoRA ≈ full-FT** (LoRA nominally ahead on ID+OOD).
> Matched comparator = A14B paper Table 4 @100k = **0.623** (our 5B ~91% of it, ~3× fewer
> active params) — *not* the 0.685 full-data SOTA. Full breakdown in `experiments.md`.

### Phase 0 — Infra ✅
PVC `think-gen-outputs-pvc` (**5 TB** rook-cephfs) bound; helper pod + A100 +
priority-0 scheduling validated (no `priorityClassName`; ≤8 A100 via `a100-limit`).

### Phase 1 — Smoke train ✅
`job-wan-1p3b-smoke.yaml` (Wan2.1-T2V-1.3B full-FT, DiffSynth example data,
2×A100, ZeRO-3) → `Complete`, **checkpoint `epoch-0.safetensors` (2.84 GB)** on
PVC. Validates the exact DiffSynth ZeRO-3 train path the TI2V-5B baseline uses.
Confirmed `metadata.csv` columns = **`video,prompt`** (`--data_file_keys video`).

### Phase 2 — VBVR data prep ✅ (full 100k, 2026-06-18)
`k8s/job-vbvr-download.yaml` fetched **all 100 generators** (first 1000
`ground_truth.mp4` each; 7 over-extracted to 6–10k ⇒ ~159k on disk).
`prepare_vbvr.py --per-generator-limit 1000 --require-exists` wrote a **balanced
`metadata.csv` = 100,000 rows (1000/gen, 100 gens)** — verified with a real CSV
parser (~5% of prompts have embedded newlines → multi-line quoted fields; never
parse with `cut`/line-tools). **VBVR-Bench** at `/outputs/vbvr-bench` (500 samples;
`In-Domain_50` + `Out-of-Domain_50`). (Was a 10k G-1-only subset through 2026-06-17.)

### Phase 3 — Eval harness ✅ (validated; harness corrected; base number to re-measure)
`run_vbvr_bench.py` (TI2V-5B I2V generation into EvalKit's
`<split>/<task>/<idx:05d>.mp4` layout, shardable, base or `--dit-path` ckpt) +
`job-vbvr-eval.yaml` → VBVR-EvalKit. Ran end-to-end on an 8-sample probe
(`mean_score = 0.1478`) on a **48 GB A6000-class** GPU (generic `nvidia.com/gpu`),
not A100.
**Resolution corrected 2026-06-16** to mirror `Video-Reason/VBVR-Wan2.2`: the
harness now generates at each bench sample's **native first-frame resolution + GT
frame count** (cover+center-crop, no stretch; `--max-pixels` caps native res to
avoid A6000 OOM at 1024²) — the old run anisotropically stretched to 480×832, so
**0.1478 is superseded; re-measure the base number with the fixed harness.**
**Running:** the full 500-sample base number (`LIMIT=0`, native-res) on 1×A6000-class
GPU → `/outputs/eval/ti2v5b-base-native/` + `.results.log`; log to `experiments.md` when done.

### Phase 4 — Fine-tune (the baseline run) 🚀 TRAINING on full 100k (2026-06-18)
`k8s/job-wan-ti2v-5b-baseline.yaml` (TI2V-5B full-FT, 4×A100, **ZeRO-2**, balanced
**100k** VBVR). Square **384×384 / `num_frames=209`** (cap; clips span 6–144f → zero truncation, VRAM-probe-verified) mirrors the VBVR authors and
keeps the 1024² square source distortion-free (DiffSynth has no AR-bucketing; a
square target makes the cover+center-crop a no-op). **Node-local NVMe data staging:**
per-step random reads of 100k tiny clips collapse cephfs (200 KB read → 4m56s →
ranks wedge in `D` state), so the job stages the balanced 100k to `/localdata`
(`emptyDir`) at startup (parallel CSV-driven copy, dir-tree pre-created to avoid the
`cp --parents` race) and trains from NVMe; cephfs only for the copy/weights/saves.
Output `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k`. **Record training loss +
throughput** on this run.

**Training config (full-FT; commit `4867c79` + staging-race fix):**

| knob | value | note |
|---|---|---|
| resolution / frames | 384×384 / **209** | square → no crop/stretch; 209 = cap (clips ≤144f) → zero truncation |
| learning_rate | 1e-5 | official full-FT value |
| epochs / dataset_repeat | **1** / 1 | 100k samples → ~25k optim steps |
| per-GPU batch | **1 (fixed)** | DiffSynth hard-wires it (maintainer, issue #501) |
| gradient_accumulation | **1** | clean-resume patch assumes global_step == one optim step |
| optimizer / scheduler | AdamW / ConstantLR | weight_decay 0.01; no warmup |
| save_steps | **500** (~50/epoch) | ~80 GB state OVERWRITTEN each save; `os.sync` flush |
| resume | **clean-resume patch** | `accelerate save_state`/`load_state` + `global_step.json` + `skip_first_batches` ⇒ gap-free epochs (old weights-only `RESUME` path disabled) |
| dataset_num_workers | 0 | `>0` forks ffmpeg in workers → decode crash |
| data location | `/localdata/vbvr` (node NVMe) | staged from cephfs at startup |
| backoffLimit | 10 | recover from preemptions |
| precision / shard | bf16 / **ZeRO-2**, no offload | ZeRO-3 resume is broken in DiffSynth; ZeRO-2 also faster (2.77 vs 4.21 s/it) |
| scheduling | priority 0 (no priorityClassName) | far less preemptible than opportunistic |
| logging | wandb `sccn` / `think-get` | |

### Phase 5 — Eval fine-tuned + report ✅ (2026-06-20)
Native-res 500-sample VBVR-Bench via `scripts/eval/launch_vbvr_eval.sh` (sharded
8×A6000 gen → VBVR-EvalKit scoring; EvalKit pre-staged at `/outputs/tools/VBVR-EvalKit`).
**Results (Overall / ID / OOD):**

| Model | Overall | In-Domain | Out-of-Domain |
|---|---|---|---|
| base (zero-shot) | **0.2955** | 0.3339 | 0.2572 |
| full-FT (step-24990) | **0.5636** | 0.6594 | 0.4677 |
| LoRA r32 (step-24990) | **0.5704** | 0.6631 | 0.4778 |

Fine-tuning ~doubles the base (+90.7% full-FT, +93.0% LoRA). **LoRA ≈ full-FT** (LoRA
nominally ahead on both ID and OOD; 161 MB adapter vs 9.3 GB full weights). Contextualized
against the **matched** A14B comparator — paper **Table 4 data-scale ablation @100k = 0.623**
(ID 0.701 / OOD 0.545), our 5B ~91% of it with ~3× fewer active params — *not* the 500k
full-data SOTA 0.685 (data-advantaged). Full breakdown + per-category in `experiments.md`.

## Built (was "still-to-build")
- ✅ `scripts/data/download_vbvr.py` — HF parquet + per-generator tar → disk.
- ✅ `scripts/data/prepare_vbvr.py` — parquet → DiffSynth `metadata.csv`.
- ✅ `scripts/eval/run_vbvr_bench.py` + `k8s/job-vbvr-eval.yaml` — generate +
  VBVR-EvalKit. DiffSynth TI2V-5B inference API confirmed
  (`WanVideoPipeline(... input_image=…)`).

## Resolved gotchas (see CLAUDE.md "Job launch idiom")
Base image lacked `git`; needed `deepspeed` + `librosa`; `| tee` masked failures
(`set -o pipefail`); private repo → think-gen staged to PVC; modelscope ~1.5 MB/s
→ **HF-prefetched local weights** via `--model_paths`; 4-GPU A100 eval
unschedulable → **eval on A6000-class generic GPU**.

## Open items / risks
- TI2V-5B full-FT **training** VRAM/throughput on 4×A100 — still unmeasured
  (only inference figures); confirm on the Phase-4 run.
- **Per-GPU batch is fixed at 1** in DiffSynth (maintainer-confirmed, issue #501;
  v2.0.13 == current `main` `2c1794d`). Effective batch scales only via GPUs ×
  grad-accum; true batch>1 needs a fork (bucket sampler + collate + batch-1
  forward audit) — not worth it for the baseline.
- **Resume is weights-only** — a preemption reloads the newest checkpoint but
  re-runs the epoch loop from 0, so repeated preemptions train >2 epochs total.
- Removing the `nautilus.io/reservation` toleration excludes reserved nodes, so
  the 4×A100 request can queue longer at opportunistic priority.
- A subset-trained baseline won't equal the paper's 500K-trained number — report
  it honestly as a *subset* baseline; scale generators if the loop is healthy.
- cephfs is slow extracting the many tiny files in a generator tar (~10k samples
  = ~50k files) — budget time for Phase-2 scale-up.
