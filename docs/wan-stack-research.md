# WAN fine-tuning & RL stack — research findings (2026-06-13)

Deep-research pass (fan-out web search → fetch 22 sources → 3-vote adversarial
verification → synthesis) plus targeted follow-up lookups to close two gaps the
verification left open (ms-swift and verl diffusion support). Goal: decide the
SFT + RL stack for training WAN on VBVR under **4×A100-80GB, ≤~8B trainable
params**.

> Confidence tags below are from the verification stage. Read this alongside
> the **Caveats** section — most VRAM/throughput numbers from official docs are
> **inference** figures, not training.

## 1. WAN model family & sizes (high confidence)

| Model | Type | Params | Fits ≤8B-trainable cap? |
|---|---|---|---|
| Wan2.1-T2V-1.3B | dense DiT, 480P (dim 1536 / 12 heads / 30 layers) | 1.3B | ✅ full FT — cheapest, ~8.19 GB *inference* |
| Wan2.1-T2V-14B | dense DiT, 480P+720P (dim 5120 / 40 heads / 40 layers) | 14B | ❌ full FT over cap → **LoRA only** |
| Wan2.1 I2V-14B / FLF2V-14B / VACE-1.3B·14B | derivatives | 1.3B / 14B | per base size |
| Wan2.2-TI2V-5B | dense, **unified T2V+I2V**, Wan2.2-VAE (4×16×16) | 5B | ✅ full FT — **recommended baseline target** |
| Wan2.2-T2V-A14B / I2V-A14B | **MoE**, two ~14B experts (high-noise early / low-noise late) | 27B total, 14B active/step | ❌ full FT trains *both* experts (~27B) → **LoRA only** |

- The A14B "14B active per step" is an **inference-compute** metric, not a
  trainable-params count — full FT updates ~27B, so it's *more* infeasible than
  the active figure implies. LoRA on A14B can fit the cap.
- Single-GPU **inference** of A14B needs ≥80GB (~65GB peak with
  `--convert_model_dtype`); one A100-80GB suffices. Multi-GPU inference uses
  FSDP + DeepSpeed-Ulysses / xDiT USP (`--dit_fsdp --t5_fsdp --ulysses_size`).

**Sources:** [Wan2.1](https://github.com/Wan-Video/Wan2.1),
[Wan2.2](https://github.com/Wan-Video/Wan2.2),
[Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B),
[Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B),
[Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B).

## 2. Supervised fine-tuning in practice (high confidence)

- **Official Wan repos ship inference only** — no training code.
- **DiffSynth-Studio** (ModelScope) is the de facto WAN training toolkit.
  Supports **LoRA and full fine-tuning** across the entire Wan2.1/2.2 family
  (incl. TI2V-5B, A14B, I2V/FLF2V/VACE/Fun/Animate/S2V), with **DeepSpeed
  ZeRO-3**, **FP8**, **layer-by-layer offload**, and **sequence parallelism**.
  Training lives under `examples/wanvideo/model_training/{lora,full,special,
  validate_lora,validate_full}/` driven by a shared `train.py`.
  - Concrete TI2V-5B LoRA recipe (`lora/Wan2.2-TI2V-5B.sh`): `--lora_base_model
    dit --lora_target_modules q,k,v,o,ffn.0,ffn.2 --lora_rank 32
    --learning_rate 1e-4 --num_epochs 5`, height 480 / width 832 / 49 frames.
    Parallel `full/Wan2.2-TI2V-5B.sh` runs the same `train.py` with
    `--trainable_models dit` for full FT.
  - Multi-GPU full FT uses `full/accelerate_config_zero3.yaml` (ZeRO-3, bf16);
    14B full FT adds `--initialize_model_on_cpu`.
- **Musubi Tuner** (kohya-ss) — lighter community LoRA CLI
  (`wan_train_network.py`, `--network_module networks.lora_wan`). Recommends
  ≥24 GB for video LoRA (community reports: Wan2.2-14B LoRA on 24 GB, 5B
  ~9.8 GB) — huge headroom on A100-80GB. Good for quick LoRA experiments, not
  full FT.
- WAN's objective is **Flow Matching within a Diffusion Transformer**
  (inference `UniPCMultistepScheduler(prediction_type="flow_prediction",
  use_flow_sigmas=True)`) — this is what makes flow-matching RL methods
  architecturally aligned.

**Sources:** [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio),
[Wan.html docs](https://diffsynth-studio-doc.readthedocs.io/en/latest/Model_Details/Wan.html),
[TI2V-5B LoRA script](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/wanvideo/model_training/lora/Wan2.2-TI2V-5B.sh),
[musubi-tuner](https://github.com/kohya-ss/musubi-tuner),
[ROCm WAN finetuning blog](https://rocm.blogs.amd.com/artificial-intelligence/finetuning-wan-part1/README.html).

## 3. ms-swift support (verified via follow-up)

**ms-swift does NOT train video/image diffusion models.** Its scope is 600+
text LLMs and 300+ multimodal *LLMs* (Qwen-VL/Omni, InternVL, etc.) —
autoregressive only. SFT/LoRA/DPO/GRPO in ms-swift target autoregressive LMs,
not diffusion DiTs. → **ms-swift is not usable for the WAN side** (it remains
the right tool for the project's VLM component).

**Source:** [modelscope/ms-swift](https://github.com/modelscope/ms-swift).

## 4. RL on video / diffusion models (verified)

- **verl** itself = LLM/VLM RL only (PPO, GRPO, GSPO, DAPO, DrGRPO, …); no
  diffusion. But **VeRL-Omni** (vLLM, pre-released 2026-05) is "a unified RL
  stack for **diffusion and omni-modal** model post-training built on top of
  verl + vllm-omni" — the verl-family path to diffusion RL.
- **DanceGRPO** — **explicitly supports Wan-2.1** (alongside SD, FLUX,
  Qwen-Image, HunyuanVideo, SkyReels-I2V). Treats Wan2.1-T2V-1.3B as an image
  gen model with HPS-v2.1 reward. Most directly-WAN-applicable RL repo found.
- **Flow-GRPO** (NeurIPS 2025, arXiv 2505.05470) — first online policy-gradient
  RL for flow-matching models; ODE→SDE conversion injects noise at a random
  step to enable group/reward-based optimization. Demonstrated on image
  flow-matching (SD3.5, FLUX, Qwen-Image); not confirmed on WAN, but
  paradigm-compatible.
- **VideoRLVR — "Video Models Can Reason with Verifiable Rewards"**
  (arXiv 2605.15458) — SDE-GRPO backbone for flow-matching **video** models with
  verifiable rewards. **Most thematically aligned with this project's
  "video reasoning" thesis** — read closely.
- **ID-Crafter** (arXiv 2511.00511) — VLM-grounded online RL for compositional
  multi-subject video generation. Relevant to the VLM→WAN conditioning loop.

**Sources:** [verl](https://github.com/verl-project/verl),
[VeRL-Omni announcement](https://vllm.ai/blog/2026-05-14-verl-omni),
[DanceGRPO](https://github.com/XueZeyue/DanceGRPO),
[Flow-GRPO](https://github.com/yifan123/flow_grpo) ([arXiv](https://arxiv.org/abs/2505.05470)),
[Video Models Can Reason w/ Verifiable Rewards](https://arxiv.org/html/2605.15458v1),
[ID-Crafter](https://arxiv.org/pdf/2511.00511).

## 5. Recommendation

| Stage | Recommendation | Rationale |
|---|---|---|
| **SFT / baseline** | **DiffSynth-Studio**, full FT of **Wan2.2-TI2V-5B** | Only de facto WAN trainer; TI2V-5B is the modern unified dense model, 5B < 8B cap, full-FT feasible on 4×A100-80GB with ZeRO-3. ms-swift can't train WAN. |
| **Smoke test** | DiffSynth-Studio, **Wan2.1-T2V-1.3B** | ~8 GB footprint → validate the data→train→eval path fast/cheap before committing to the 5B run. |
| **RL (later)** | **DanceGRPO** (Wan-native, fastest start) or **VeRL-Omni** (verl continuity); study **VideoRLVR / Flow-GRPO** for a video-reasoning reward | DanceGRPO already wires Wan2.1 + GRPO. VideoRLVR is the closest prior art to our reasoning objective. verl alone won't work for WAN. |

## Caveats & open questions

1. **Inference vs training numbers.** Almost all VRAM/throughput figures above
   (8.19 GB, ~65 GB, 80 GB, 24 GB) are **inference** specs from vendor docs.
   Training memory is higher (optimizer states, grads, activations, long video
   sequences). Only training-specific evidence: musubi ≥24 GB LoRA + the
   existence of DiffSynth ZeRO-3 configs. **Measure real training VRAM/throughput
   on our 4×A100 before trusting the budget.**
2. DanceGRPO treats Wan2.1 "as an image generation model" with an image reward
   (HPS-v2.1) — not a video-reasoning reward. Our reward design is unsolved.
3. Frameworks move fast (musubi already lists FLUX.2/Z-Image); re-check exact
   script flags/model lists before relying on them.
4. Not separately verified: HF `diffusers`/`finetrainers` as full-FT paths;
   broader RL survey (DDPO, Diffusion-DPO) beyond the methods above.
