# VBVR baseline plan — Wan2.2-TI2V-5B full-FT (decided 2026-06-16)

**Goal:** a *measured* VBVR-Bench baseline for Wan2.2-TI2V-5B — both the
**zero-shot base** score and the **fine-tuned** score — while proving the
data → train → eval pipeline works end-to-end.

**Setup:** DiffSynth-Studio, full FT of the `dit` (DeepSpeed ZeRO-3, 4×A100-80GB
for training; `priorityClassName: opportunistic`). Conditioning = image+text →
video — `--extra_inputs input_image` auto-derives the conditioning image from
the **video's first frame**, so the metadata is just `video,prompt`.
**Metric = VBVR-Bench `mean_score`** (In-Domain / Out-of-Domain / Overall) via
VBVR-EvalKit. Reference comparator: VBVR-Wan2.2 (A14B) = 0.685.

## Status (2026-06-16): Phases 0–3 done; Phase 4 launched (training); Phase 5 next

### Phase 0 — Infra ✅
PVC `think-gen-outputs-pvc` (**5 TB** rook-cephfs) bound; helper pod + A100 +
opportunistic scheduling validated.

### Phase 1 — Smoke train ✅
`job-wan-1p3b-smoke.yaml` (Wan2.1-T2V-1.3B full-FT, DiffSynth example data,
2×A100, ZeRO-3) → `Complete`, **checkpoint `epoch-0.safetensors` (2.84 GB)** on
PVC. Validates the exact DiffSynth ZeRO-3 train path the TI2V-5B baseline uses.
Confirmed `metadata.csv` columns = **`video,prompt`** (`--data_file_keys video`).

### Phase 2 — VBVR data prep ✅ (subset)
`download_vbvr.py` fetched `data/metadata.parquet` + `tars/G-1_object_trajectory…`
(HF) and extracted **10,000 samples**; `prepare_vbvr.py` wrote
`/outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv` (10k rows, `video,prompt`).
**VBVR-Bench** downloaded to `/outputs/vbvr-bench` (500 samples; `In-Domain_50`
+ `Out-of-Domain_50`). Scale to more generators later (paper shows 0→500K helps).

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

### Phase 4 — Fine-tune (the baseline run) 🚀 LAUNCHED 2026-06-16
`k8s/job-wan-ti2v-5b-baseline.yaml` submitted (TI2V-5B full-FT, 4×A100, ZeRO-3,
on the 10k G-1 subset). Square **384×384 / `num_frames=61`** mirrors the VBVR
authors' recipe and keeps the 1024² square source distortion-free (DiffSynth has
no AR-bucketing; a square target makes the cover+center-crop a no-op). **Record
real training VRAM + throughput** on the first run (so far inference-only).
Status: pod `Pending` for a non-reserved 4×A100 slot (the `nautilus.io/reservation`
toleration was removed, so reserved nodes are off-limits).

**Training config (full-FT, per DiffSynth `train.py`/`runner.py`; commit `2c382e6`):**

| knob | value | note |
|---|---|---|
| resolution / frames | 384×384 / 61 | square → no crop/stretch |
| learning_rate | 1e-5 | official full-FT value |
| epochs / dataset_repeat | 2 / 1 | 10k samples → ~20k sample-views, ~2.5k optim steps |
| per-GPU batch | **1 (fixed)** | DiffSynth hard-wires it (maintainer, issue #501); not configurable |
| gradient_accumulation | 2 | → **effective batch = 4 GPU × 1 × 2 = 8** |
| optimizer / scheduler | AdamW / ConstantLR | weight_decay 0.01; no warmup |
| gradient_clipping | 1.0 | injected into a patched ZeRO-3 config |
| save_steps | 250 (~10/epoch) | bounds preemption loss |
| resume_from_checkpoint | auto (newest in OUTPUT_PATH) | **weights-only** — reloads DiT weights, re-runs epoch loop (no optimizer/step state) |
| dataset_num_workers | 8 | video decode is CPU-bound |
| backoffLimit | 6 | recover from several preemptions |
| logging | wandb `sccn` / `think-get`, `--enable_wandb_log` | was silently off before |
| precision / shard | bf16 / ZeRO-3, no offload | fits 5B on 4×80 GB |

### Phase 5 — Eval fine-tuned + report ⏳
Re-run `job-vbvr-eval.yaml` with `DIT_PATH=/outputs/checkpoints/<run>/epoch-*.safetensors`
→ `mean_score`. Log base vs fine-tuned to `experiments.md`; contextualize vs
A14B = 0.685.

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
