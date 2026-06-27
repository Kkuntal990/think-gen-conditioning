# think-gen

Research on **video reasoning**: a VLM extracts long-context, reasoning-level
information from a video and conditions a **video generation model (WAN)** to
improve video reasoning — adapting arXiv:2603.22281 by replacing its JEPA model
with WAN. Trained/evaluated on the **VBVR dataset**
([Video-Reason/VBVR-Dataset](https://huggingface.co/datasets/Video-Reason/VBVR-Dataset),
arXiv:2602.20159).

> **Status (2026-06-27): VLM→WAN conditioning underway (Approach B).** Extracted
> frozen **Qwen3-VL-8B-Thinking** reasoning features for the full **100k** VBVR
> training set — a **two-stage v2 cache** per clip (prefill view: image+instruction
> +first-16 think; post-gen view: last-768 think; 8-layer tap *including* the final
> layer; `</think>` forced at a 512 thinking-budget via vLLM). The connector + WAN
> patch now read the v2 cache (stage-aware, prefill-dominant). **Next (in progress):**
> conditioned SFT — **LoRA** (rank 32, lr 1e-4) on the DiT + trained connector +
> gated cross-attn branches (~670M trainable), 384²/209, prefill+postgen, matched to
> the **0.5704 LoRA baseline** except for the conditioning; then VBVR-Bench. See
> [`experiments.md`](experiments.md) and
> [`docs/vlm-wan-conditioning-plan.md`](docs/vlm-wan-conditioning-plan.md).
>
> **Baseline (2026-06-20), Phases 0–5** — [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
> fine-tuned **Wan2.2-TI2V-5B** on the balanced 100k VBVR (1 epoch); native-res
> VBVR-Bench `mean_score` (500 samples):
>
> | Model (100k) | Overall | In-Domain | Out-of-Domain |
> |---|---|---|---|
> | base (zero-shot) | 0.2955 | 0.3339 | 0.2572 |
> | full-FT | **0.5636** | 0.6594 | 0.4677 |
> | LoRA r32 | **0.5704** | 0.6631 | 0.4778 |
>
> Fine-tuning ~doubles the base (+90–93%), and **rank-32 LoRA matches full FT** (161 MB
> adapter vs 9.3 GB weights). At the matched 100k budget our 5B reaches **~91% of the
> A14B-LoRA** (paper Table 4 @100k = 0.623) with ~3× fewer active params. See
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
| `src/think_gen/` | Library: VBVR→DiffSynth data conversion, VLM-conditioning (prompt/tap config, connector, WAN patch), eval/metrics |
| `scripts/` | CLI entry points (data prep, VLM feature extraction, train, eval) |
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
