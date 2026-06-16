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

## Status (2026-06-16): Phases 0–3 done; Phases 4–5 remaining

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
**Pending:** the full 500-sample base number (`LIMIT=0`) on the corrected harness.

### Phase 4 — Fine-tune (the baseline run) ⏳ NEXT
`kubectl apply -f k8s/job-wan-ti2v-5b-baseline.yaml` (TI2V-5B full-FT, 4×A100,
ZeRO-3, on the VBVR subset). **Trains at square 384×384, `num_frames=61`** (job
env) — mirrors the VBVR authors' recipe and matches the 1024² square source
distortion-free (DiffSynth has no AR-bucketing; a square target makes the
cover+center-crop a no-op). Checkpoint frequently (preemptible). **Record real
training VRAM + throughput** (our numbers so far are inference-only). Wired and
ready; not yet launched.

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
- A subset-trained baseline won't equal the paper's 500K-trained number — report
  it honestly as a *subset* baseline; scale generators if the loop is healthy.
- cephfs is slow extracting the many tiny files in a generator tar (~10k samples
  = ~50k files) — budget time for Phase-2 scale-up.
