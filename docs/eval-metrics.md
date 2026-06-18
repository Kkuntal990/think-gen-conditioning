# Evaluation & metrics for the WAN-on-VBVR baseline (2026-06-13)

From a deep-research metrics survey + direct inspection of the VBVR authors'
repos. **The headline metric is VBVR-Bench, not a generation-quality score.**

> **Implemented & validated (2026-06-16).** Our harness is
> `scripts/eval/run_vbvr_bench.py` + `k8s/job-vbvr-eval.yaml`: generate
> image+text→video with Wan2.2-TI2V-5B into EvalKit's
> `<split>/<task>/<idx:05d>.mp4` layout, then `run_evaluation.py
> --model_path <out> --gt_base /outputs/vbvr-bench`. Ran end-to-end on an
> 8-sample probe (`mean_score` 0.1478) on a 48 GB **A6000-class** GPU
> (inference ~27 GB; no A100 needed). Score the base with `DIT_PATH=""` or a
> fine-tuned checkpoint with `DIT_PATH=<…>/epoch-*.safetensors`.
>
> **Resolution corrected 2026-06-16** to mirror `Video-Reason/VBVR-Wan2.2`: the
> harness now generates at each bench sample's **native first-frame resolution +
> ground-truth frame count** (cover+center-crop, never anisotropic stretch;
> `--max-pixels` caps native res to avoid OOM at 1024²) — handling the
> heterogeneous bench (640×480, 1024², …). The 0.1478 probe used the earlier
> harness that stretched to 480×832, so **it is superseded — re-measure** the
> base number with the corrected harness. *(In progress 2026-06-16: full
> 500-sample base eval running at native res on a 1×A6000-class GPU →
> `/outputs/eval/ti2v5b-base-native/`.)*

## Primary metric — VBVR-Bench (via VBVR-EvalKit)

The VBVR paper ("Very Big Video Reasoning": 200 tasks, 1M+ clips; reasoning over
continuity / interaction / causality) ships its own benchmark, **VBVR-Bench**,
evaluated by [`Video-Reason/VBVR-EvalKit`](https://github.com/Video-Reason/VBVR-EvalKit):

- **Rule-based, human-aligned scorers** (task rules in `task_rules.json`) —
  explicitly *not* model-based judging, FVD, or VBench. "Reproducible and
  interpretable diagnosis of video reasoning capabilities."
- **Headline number: `mean_score`** reported per split — **In-Domain_50**,
  **Out-of-Domain_50**, **Overall** — plus `by_task` and `by_category`
  breakdowns. There is a public **VBVR-Bench leaderboard**.
- **How `mean_score` is actually computed (verified 2026-06-17).**
  `run_evaluation.py` (the entry point we use) calls each task evaluator with
  `task_specific_only=True`, so the score that flows into `mean_score` is the
  **per-task rule score ONLY** — *not* the 5-dimension weighted blend
  (`first_frame_consistency` 0.15 / `final_frame_accuracy` 0.35 /
  `temporal_smoothness` 0.15 / `visual_quality` 0.10 / `task_specific` 0.25),
  which only runs on the separate `evaluate.py`/`VBVRBench` path we do **not**
  use. `mean_score = sum(scores)/len(scores)` is a **flat per-sample arithmetic
  mean** (Overall spans all 500 samples; *not* a mean-of-task-means). The
  task-rule evaluators still read frames (incl. the final frame), so native-res
  generation + matching the GT frame count still matter for fidelity.
- Run:
  ```bash
  pip install -e .   # VBVR-EvalKit
  vbvr-evaluate --videos_path /path/to/model_outputs --gt_path /path/to/VBVR-Bench
  # or: python run_evaluation.py --model_path <outputs> --gt_base <VBVR-Bench>
  ```
  Inputs: generated videos in `In-Domain_50/` + `Out-of-Domain_50/` matching the
  GT structure; ground truth pulled from HF.

**=> Our baseline's reported number must be VBVR-Bench mean_score**, so we are
comparable to the leaderboard.

## Reference WAN recipe — VBVR-Wan2.2

[`Video-Reason/VBVR-Wan2.2`](https://github.com/Video-Reason/VBVR-Wan2.2) is the
authors' fine-tuning reference (a DiffSynth-Studio fork):

- Model: **Wan2.2-I2V-A14B** (14B MoE, image-to-video). I2V matches VBVR's
  first-frame -> ground-truth-video structure.
- Method: **LoRA**, training *two* adapters — high-noise expert (timestep
  0–0.358) and low-noise expert (0.358–1.0). (A14B full FT is infeasible under
  our 8B cap; LoRA is the feasible path — consistent with `wan-stack-research.md`.)
- Data: directory-per-sample layout
  `data/VBVR-Dataset/<generator>/<task_id>/{first_frame.png, prompt.txt,
  ground_truth.mp4, final_frame.png?, metadata.json?}` + `configs/vbvr_dataset.json`
  (NOT the flat `metadata.csv` that plain DiffSynth `UnifiedDataset` uses).
- Train: `bash scripts/Wan2.2-I2V-14B_vbvr_dataset.sh` (env-tunable
  `NUM_GPUS`/`NUM_NODES`/`MASTER_ADDR`; default 8 GPU/node, multi-node capable).
- Eval: `examples/wanvideo/model_training/validate_lora/eval_vbvr_bench.py`
  generates on VBVR-Bench, then VBVR-EvalKit scores -> leaderboard.

## Supplementary generation-quality metrics (survey)

Report these *alongside* VBVR-Bench for video-quality context, never as the
headline:

- **VBench** (`pip install vbench`; CVPR 2024, arXiv:2311.17982) — 16
  disentangled dims (subject/background consistency, temporal flickering, motion
  smoothness, dynamic degree, aesthetic + imaging quality, text-video alignment,
  …). Community standard, public leaderboard.
- **VBench-2.0** (arXiv:2503.21755) — "intrinsic faithfulness": **Physics** +
  **Commonsense** (and Human Fidelity / Controllability / Creativity), 18
  fine-grained dims. The reasoning-relevant generation-quality axes.
- **VBench++** (arXiv:2411.13503) — adds I2V + trustworthiness.
- **FVD** — **supplementary only.** Documented as content-biased toward
  per-frame quality, *insensitive to temporal/motion corruption*, gameable
  (reducible by ~half without improving motion), and non-Gaussian (Fréchet
  assumption violated). Refs: "On the Content Bias in FVD" (CVPR 2024,
  arXiv:2404.12391), "Beyond FVD" (ICLR 2025, arXiv:2410.05203). Prefer **JEDi**
  (V-JEPA + MMD): no Gaussian assumption, ~16% of FVD's samples, +34% human
  alignment.

## Decision (2026-06-16)

Baseline = **independent Wan2.2-TI2V-5B full-FT** (cheaper, full FT, the
VideoRLVR RL base → sets up the SFT→RL arc). The canonical **VBVR-Wan2.2**
A14B-LoRA recipe (0.685, leaderboard-comparable) is kept as the fallback
comparator. Either way the headline metric is VBVR-Bench `mean_score` via
VBVR-EvalKit, and the 1.3B smoke test validates the path. Execution plan:
[`baseline-plan.md`](baseline-plan.md).
