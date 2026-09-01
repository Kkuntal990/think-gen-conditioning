# think-gen-conditioning

**VLM→WAN conditioning for video reasoning.** A VLM (Qwen3-VL) reads the first frame and
the task prompt of a [VBVR](https://huggingface.co/datasets/Video-Reason/VBVR-Dataset)
(arXiv:2602.20159) clip and emits reasoning output; that output conditions a
**Wan2.2-TI2V-5B** video-generation model during training and/or inference. The idea adapts
arXiv:2603.22281 by replacing its JEPA predictor with WAN. Metric: VBVR-Bench `mean_score`
from the authors' rule-based VBVR-EvalKit.

> **Provenance.** Split out of [`think-gen`](https://github.com/Kkuntal990/vbvr-realignment)
> on 2026-09-01. `main` here is the former `experiment/vlm-wan-conditioning` branch with its
> full history; `archive/prefill-only` is the stale early branch. The dataset work
> (training-prompt de-leak, VBVR-Natural bench) stayed in that repo, now named
> **`vbvr-realignment`**. Both share the Nautilus cluster, the `/outputs` PVC and the EvalKit
> harness.

## Status (2026-09-01)

| Arm (Wan2.2-TI2V-5B, 100k VBVR, re-scored EvalKit) | Overall |
|---|---|
| base (zero-shot) | 0.3026 |
| full-FT | 0.5791 |
| LoRA r32 (the plain baseline) | **0.5866** |
| **Run A** — connector on 32B **hidden states**, healthy mechanism | 0.5350 |
| **Run B** — DiT trained on 32B **plan text** | 0.6085 |
| **blind-32B plan text at eval time, zero retraining** | **0.6212** |
| A14B dual-LoRA (scale comparator, no conditioning) | 0.6261 |

- **Hidden-state injection is a measured dead end** (2026-08-13): the connector was
  demonstrably live and the score was still below plain LoRA. Health and utility are
  decoupled; the decodability probe found no decodable structure in a one-frame plan beyond
  first-frame + prompt. Do not iterate on the injection path.
- **Plan text dominates**, and the best number in the project needs no retraining. The
  oracle-plan ceiling is +0.084; correctness pays In-Domain, the OOD gain is generic prose.
- **Current arm — perception text** (a symbol table of the first frame, 32B planner). The
  200-clip stratified smoke passed every gate on 2026-08-25; the 100k extraction (~520 GPU-h)
  is an owner decision and has **not** been launched.
- The family-clustered noise band on the 500-sample bench is **±0.04**; deltas inside it are
  not results. Full log: [`experiments.md`](experiments.md).

## Layout

| Path | Contents |
|------|----------|
| `src/think_gen/` | `connector.py` (Perceiver connector), `wan_patch.py` (runtime DiT patch), `conditioning.py` (VLM prompt / taps / cache schema), `anchor_losses.py`, `instrumentation.py`, `plan_cfg.py`, `planprobe/` (decodability probe), `data.py` |
| `scripts/data/` | VLM feature / plan-text / perception-text extraction (vLLM), metadata builders, cache checks |
| `scripts/train/` | `train_vlm_cond.py` (DiffSynth integration), `launch_vlm_cond.sh`, overfit harness, clean-resume patch |
| `scripts/eval/` | conditioned + plain VBVR-Bench eval launchers, paired/clustered comparison, re-score verification |
| `scripts/analysis/` | health gates, connector forensics, perception gates, plan-probe pipeline |
| `experiments/` | decodability probe v1/v2 |
| `k8s/` | Job/pod manifests (namespace `svcl-self-improve`) |
| `project-slides/` | the 27-slide ThinkGen deck |
| `experiments.md` | run log (newest first) |

`CLAUDE.md`, `AGENTS.md` and `docs/` are local-only (gitignored) by project convention.

## Develop

```bash
uv sync --extra dev          # tests run with stubs — no torch needed locally
ruff format src tests scripts && ruff check src tests scripts
uv run pytest tests -v
```

Cluster runs go through the launchers (`scripts/train/launch_vlm_cond.sh`,
`scripts/eval/launch_vbvr_eval_vlmcond.sh`, `scripts/data/launch_vlm_extract_vllm.sh`),
which stage this repo to `/outputs/think-gen-vlmcond-src` on the shared PVC and render the
`k8s/` templates. The Python package is still named `think_gen`; PVC paths depend on it.

## Stack

WAN is a flow-matching Diffusion Transformer, so it is trained with
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (pinned commit
`a205acb`, LoRA + full FT, ZeRO-2); ms-swift / verl cannot train it. The VLM side uses
vLLM for extraction. Compute: 4–8×A100-80GB (priority 0) and opportunistic H100 on Nautilus.
