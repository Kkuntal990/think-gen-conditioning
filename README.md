# think-gen

Research on **video reasoning**: a VLM extracts long-context, reasoning-level
information from a video and conditions a **video generation model (WAN)** to
improve video reasoning — adapting arXiv:2603.22281 by replacing its JEPA model
with WAN. Trained/evaluated on the **VBVR dataset**
([Video-Reason/VBVR-Dataset](https://huggingface.co/datasets/Video-Reason/VBVR-Dataset),
arXiv:2602.20159).

> **Status: scaffolding.** First milestone is a *measured* **WAN baseline on
> VBVR** — Wan2.1-T2V-1.3B smoke test → Wan2.2-TI2V-5B full fine-tune — using
> [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio).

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
