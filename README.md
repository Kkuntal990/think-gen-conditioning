# think-gen

Research on **video reasoning**: a VLM extracts long-context, reasoning-level
information from a video and conditions a **video generation model (WAN)** to
improve video reasoning — adapting arXiv:2603.22281 by replacing its JEPA model
with WAN. Trained/evaluated on the **VBVR dataset**
([Video-Reason/VBVR-Dataset](https://huggingface.co/datasets/Video-Reason/VBVR-Dataset),
arXiv:2602.20159).

> **Status (2026-06-16): Phase 4 launched.** Using
> [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio): Phases 0–3
> (infra, 1.3B smoke train, VBVR data prep, eval harness) are done and the
> data→train→eval path is proven. The **Wan2.2-TI2V-5B full fine-tune (Phase 4)**
> is now queued on 4×A100 (square 384², effective batch 8, frequent checkpoints +
> auto-resume, wandb), and the corrected **native-res base eval** is re-measuring
> the 500-sample VBVR-Bench `mean_score` (the earlier 0.1478 8-sample probe used a
> since-fixed stretched harness). **Next:** training loss/VRAM + base vs
> fine-tuned scores (Phase 5). See [`experiments.md`](experiments.md) and
> [`docs/baseline-plan.md`](docs/baseline-plan.md).

## Why DiffSynth-Studio (not ms-swift / verl)

WAN is a flow-matching Diffusion Transformer. ms-swift and verl train only
autoregressive LLMs/VLMs and cannot train diffusion video models.
DiffSynth-Studio is the de facto WAN trainer (LoRA + full FT, DeepSpeed ZeRO-3,
FP8, layer-by-layer offload, sequence parallelism). Full findings + citations:
[`docs/wan-stack-research.md`](docs/wan-stack-research.md).

## Layout

| Path | Contents |
|------|----------|
| `src/think_gen/` | Library: VBVR→DiffSynth data conversion, eval/metrics |
| `scripts/` | CLI entry points (data prep, eval) |
| `k8s/` | PVC, helper pod, and training Job manifests (namespace `svcl-self-improve`) |
| `docs/` | Design + research notes |
| `experiments.md` | Run log |

## Develop

```bash
uv sync --extra dev
ruff format src/ tests/ scripts/ && ruff check src/ tests/ scripts/
uv run pytest tests/ -v
```

## Compute

4×A100-80GB on Nautilus. Feasible to train under a ~8B trainable-param budget:
Wan2.1-T2V-1.3B and Wan2.2-TI2V-5B (full FT). Larger WAN variants
(Wan2.1-14B, Wan2.2-A14B MoE) are LoRA-only.
