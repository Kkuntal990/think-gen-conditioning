# How the field handles "the VLM generates too long" — research memo

**Question (2026-06-26):** Our VLM→WAN conditioning prompts Qwen3-VL-8B-Thinking to *generate* a chain-of-thought plan from one frame, then caches the decoder hidden states. The Thinking model won't terminate — **59% of clips hit 2048 tokens without emitting `</think>`, 39% even at 4096**. We can't just keep raising `max_new_tokens`. How does prior work (VLM/LLM-conditioned image/video diffusion, planning) keep generation bounded — by prompting, settings, or architecture?

**One-line answer:** *Nobody conditions a diffusion/video model on open-ended autoregressive generation.* The field uses the LLM/VLM as a **pure encoder** — one prefill `forward(..., output_hidden_states=True)` over the prompt, no `.generate()`. Our open-ended CoT is the anomaly, not the norm. The fix is to **stop depending on generation length**: condition on prefill/encoder hidden states, and if we keep any reasoning, **hard-cap it** (forced `</think>`) or **bound it with a fixed schema**.

This memo was compiled from a 5-way parallel literature sweep; every arXiv ID below was verified by the researching agents.

---

## 1. The unanimous pattern: LLM/VLM as a *pure encoder* (prefill, no generation)

Across text-to-image and text-to-video, the conditioning signal is a **single non-autoregressive forward pass** over the prompt. Generation length is simply not in the loop.

| Work | arXiv | Encoder | What's tapped | Code |
|---|---|---|---|---|
| **Bernini** (ByteDance) — *nearest cousin* | 2605.22344 | **frozen Qwen2.5-VL-7B** | **prefill** hidden states → masked target ViT semantic tokens (flow-matching) → **video DiT cross-attn** | — |
| **HunyuanVideo** (Tencent) — *canonical decoder-only→video* | 2412.03603 | decoder-only MLLM (`llava-llama-3-8b`) | **prefill**, layer **−2**; + system-prompt template, crop template tokens, **bidirectional refiner** | [Tencent-Hunyuan/HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo) |
| **UniFusion** (Adobe) — *closest frozen-VLM analog* | 2510.12789 | **frozen InternVL3-8B** | **multi-layer** (Layerwise Attention Pooling, every 3rd) + **bidirectional refiner** | (Adobe) |
| **Wan2.1/2.2** (our base) | 2503.20314 | umT5 (bidirectional, encoder-only) | single forward, cross-attn every DiT block | [Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1) |
| **MindOmni** | 2505.13031 | **frozen** Qwen2.5-VL + 2-layer connector | hidden states (not text) → diffusion; `<think>` format reward; *"longer ≠ better"* (Fig.5) | [TencentARC/MindOmni](https://github.com/TencentARC/MindOmni) |
| **Think-Then-Generate** | 2601.10332 | LLM encoder | reasons → **structured description** → hidden states → DiT | [zhijie-group/Think-Then-Generate](https://github.com/zhijie-group/Think-Then-Generate) |
| **ThinkAct** | 2507.16815 | **frozen Qwen2.5-VL** | reasoning → **32-query Q-Former → fixed-length latent** → DiT action policy | — |
| **GR00T N1** (NVIDIA) | 2503.14734 | Eagle-2 VLM | hidden states (no text gen) → diffusion DiT; **12th/middle layer > final, faster AND better** | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) |

**Takeaway:** the two structurally-identical published systems to ours — **Bernini** (frozen Qwen-VL → video DiT) and **HunyuanVideo** (decoder-only MLLM → video DiT) — both condition on **prefill**, not generation. ThinkJEPA (our north star, 2603.22281) is the same: encoder tokens + a hard-capped ~16-token AR stub, never an open chain.

---

## 2. The decoder-only "messy hidden states" playbook (3 techniques)

When the encoder is a decoder-only LLM/VLM (our case), causal hidden states are "messy." The field consistently does three things — and **we already have two of them** (multi-layer cache, RMSNorm + zero-init gate). The missing one is the bidirectional refiner.

1. **Intermediate / multi-layer, not the last layer.** The final layer over-specializes to next-token prediction.
   - HunyuanVideo layer **−2** (2412.03603); Lumina-Next **−2** (2406.18583); LI-DiT **−3** (2406.11831); UniFusion every-3rd (2510.12789); Playground v3 **all layers** mirrored per-block (2409.10695).
   - *"Comprehensive Study of Decoder-Only LLMs for T2I"* (**2506.08210**, CVPR 2025): *"last-layer embeddings… leads to inferior performance"; layer-normalized averaging across all layers is best.*
   - Independent corroboration: GR00T's 12th-layer result (2503.14734); *Layer by Layer* (2502.02013, ICML 2025); ThinkJEPA ablation (multi-layer ADE **0.061** vs last-layer **0.128**).
   - **Status for us: already done** — we cache `[0,5,10,15,20,25,30,35]`.
2. **Normalize the variance.** Decoder-only embeddings have variance orders of magnitude larger than T5 → training NaNs.
   - **Sana** (2410.10629): *"RMSNorm to normalize variance to 1.0"* + **learnable scale init 0.01**; without it *"training loss frequently NaN."* [NVlabs/Sana](https://github.com/NVlabs/Sana)
   - **Lumina** (2405.05945 / 2406.18583): in-DiT RMSNorm + **zero-init tanh-gated cross-attention** (signal ramps from zero). [Alpha-VLLM/Lumina-T2X](https://github.com/Alpha-VLLM/Lumina-T2X)
   - **Status for us: already done** — connector has `in_norm = RMSNorm` ("Sana rescue") + zero-init gate.
3. **Re-mix causal tokens with a small bidirectional refiner.** Causal attention under-encodes later prompt tokens; a few full-self-attention blocks fix it so the tokens behave like Wan's bidirectional umT5.
   - **LI-DiT** (2406.11831): "Linguistic Token Refiner" = *discard the causal mask → full attention*, zero-init gated; names the two pathologies (next-token objective + positional bias) and prescribes an **instruction prompt** ("Describe the … color, shape, size, texture, quantity, text, spatial relationships …") then **crop instruction tokens**.
   - **HunyuanVideo** + **UniFusion**: same bidirectional refiner; **Step-Video-T2V** (2502.10248) pairs the decoder-only LLM with a bidirectional CLIP branch.
   - **Status for us: MISSING — this is the highest-value architectural add.**

Lightweight bridge precedent (everything frozen, only the connector trains): **ELLA** (2403.05135) — Timestep-Aware Semantic Connector = Perceiver-resampler + AdaLN(timestep). [TencentQQGYLab/ELLA](https://github.com/TencentQQGYLab/ELLA). (Our connector is already this shape.)

---

## 3. If we keep *any* generation: training-free length control

The literature's #1 fix is "don't generate," but if we want a bounded reasoning signal, these are the training-free levers (frozen model, vLLM 0.23):

- **vLLM native `thinking_token_budget`** — *the primary tool, present in 0.23.0* (release notes cite PR #43402 validation). With `--reasoning-parser qwen3`, a `ReasoningBudgetLogitsProcessor` counts tokens inside `<think>…</think>` and at the budget **masks all logits except the end-of-thinking bridge → forces `</think>`**, then proceeds to the answer. This mirrors Qwen's official DashScope `thinking_budget`. [vLLM reasoning docs](https://docs.vllm.ai/en/latest/features/reasoning_outputs/). **Caveat:** offline plumbing for this param has been buggy on older builds → must smoke-test on a *VL* checkpoint.
  ```python
  from vllm.config import ReasoningConfig
  llm = LLM("Qwen/Qwen3-VL-8B-Thinking", reasoning_parser="qwen3",
            reasoning_config=ReasoningConfig(reasoning_start_str="<think>",
              reasoning_end_str="I have to give the solution based on the thinking directly now.</think>"))
  SamplingParams(max_tokens=4096, thinking_token_budget=256)
  ```
- **s1 "budget forcing"** (2501.19393, EMNLP 2025; [simplescaling/s1](https://github.com/simplescaling/s1)) — robust fallback: decode loop that injects `</think>` (+ "Final Answer:") at the cap. Fully under our control → cache states exactly at the cut. (Use only the *forced-termination* half; "Wait" injection *lengthens* and is the opposite of what we want.)
- **Adaptive early-exit** (training-free): DEER (2504.15895), ThinkBrake (2510.00546), ThinkLess (2505.15684). ThinkLess's finding is useful: answer tokens attend mostly to the `</think>` terminator → **states near `</think>` are the information-rich ones to cache.**
- **Prompt reducers (soft):** Chain of Draft (2502.18600, *"≤5 words per step"*), TALE-EP (2412.18547, "use less than [budget] tokens"). Caveat: dedicated Thinking models (RL-trained toward verbosity) may partly ignore "be terse," and terse-CoT can hurt if it truncates before an answer → always pair with a hard cap.
- **Not available:** Qwen3-VL-Thinking has **no `enable_thinking=False`** (it's a dedicated always-reasons checkpoint; `/no_think` is ignored). To get zero thinking you'd swap to a `-Instruct` checkpoint (changes the cached states).

---

## 4. If we keep generation as a *plan*: bound it by structure

Every LLM-planned generator bounds the plan by **structure**, never by a learned stop token. The plan is a small, enumerable, schema-constrained object, and the LLM is **frozen/prompted**:

- **Fixed-geometry per-frame captions:** Free-Bloom (2309.14494, *plan length = K=6 frames*), DirecT2V (2305.14330, *inject N & FPS → one caption/frame*).
- **Fixed-frame JSON of `{name, box}`:** LVD (2309.17444, hardcoded 6-frame JSON; [code](https://github.com/TonyLianLong/LLM-groundedVideoDiffusion) `prompt.py`), VideoDirectorGPT (2309.15091, box quantized to 0.05), VideoTetris (2406.04277), DreamRunner (2411.16657, 6–8 scenes × 6 keyframes).
- **Bounded JSON shot lists w/ word caps:** Vlogger (2401.09414, ≤10 words/shot, time<10s), VideoStudio (2401.01256).
- **Image-gen reasoning bounded by schema:** RPG (2401.11708, region grammar `"1,1;1"` + per-region captions; [code](https://github.com/YangLing0818/RPG-DiffusionMaster)), GoT (2503.10639, object-slot + boxes), GoT-R1 (2505.17022).
- **Enforce the schema at decode time:** grammar-constrained decoding via **XGrammar** (vLLM default), Outlines, lm-format-enforcer — `guided_json`/`structural_tag`. **Crucial limitation:** with `--reasoning-parser qwen3`, structured outputs are enforced **only after `</think>`** — they shorten the *answer*, not the reasoning. **Must be paired with `thinking_token_budget`.**
- **If we ever fine-tune the planner:** ShortCoTI (2510.05593) — difficulty-adaptive brevity RL, **−54% reasoning length, quality preserved**; explicitly targets "visual overthinking." Diagnosis from *Concise Reasoning via RL* (2504.05185): non-termination is an RL-training artifact → a decoding-time hard cap is the right frozen-model remedy.

---

## 5. Does the reasoning even need to be *generated*? (the deeper point)

- **ECoT-Lite** (2505.08243): the benefit of embodied chain-of-thought is a **representation effect in the weights** — you can **drop generated reasoning at inference for ~3× speedup with no loss.** (Caveat: that model was *trained* with reasoning; ours is frozen.)
- **COCONUT** (2412.06769, Meta): reason in the **last hidden state fed back as input**, not decoded — *"most word tokens ensure coherence, not reasoning."*
- **ThinkJEPA** (2603.22281): encoder/prefill stream + a **hard-capped ~16-token AR stub**; ablation shows the AR stub helps trajectory metrics slightly, mid-layer prefill helps latent forecasting. → a *short* reasoning stub can add value; an *open* chain is never needed.
- **Platonic Representation Hypothesis** (2405.07987): representations converge across models/modalities → frozen VLM prefill states are a portable conditioning signal.

---

## 6. Recommendation for think-gen

The evidence is one-sided: **shift the conditioning signal from open-ended generation to prefill/encoder features, and bound any reasoning by construction.** Concretely, in increasing reasoning content:

**Tier 0 — immediate, smallest change (kills the bug now).** Add **`thinking_token_budget` (≈256) + `--reasoning-parser qwen3`** to the vLLM extractor. This forces `</think>` at the cap → **100% of clips "conclude," deterministic bounded cache, no more 59% truncation** — without touching the frozen weights or the connector. *First action: a 15-line smoke test that the param actually fires on the VL checkpoint in our 0.23 build* (it's been buggy on older/text-only builds).

**Tier 1 — design realignment (the literature's consensus, our north stars Bernini + ThinkJEPA).** Treat the signal as **prefill-dominant**: the VLM's encoding of `[system + image + instruction]` is the backbone (it's already ~70% of our cache), with a **short hard-capped reasoning stub** as an optional augment. Run the A/B: **prefill-only vs prefill + 256-token-capped-think**. This is exactly ThinkJEPA's encoder + short-AR recipe and Bernini's prefill recipe.

**Tier 2 — connector upgrade (highest-value missing piece).** Add a **small bidirectional refiner** (2–4 full-self-attention blocks, zero-init gated) before/inside the connector, à la HunyuanVideo / UniFusion / LI-DiT — because Qwen3-VL is causal and Wan2.2 expects bidirectional umT5-style tokens. We already have the multi-layer tap and the Sana RMSNorm + zero-init gate.

**Tier 3 — optional structured-plan variant.** If we want an explicit, parseable plan: `thinking_token_budget` + **grammar-constrained JSON** (fixed fields: objects / motions / final config) via XGrammar, and cache hidden states over the bounded plan. RPG/GoT/LVD path.

**What to drop:** chasing closure by raising `max_new_tokens` (diminishing returns, ~39% structural non-convergence). **What we already got right:** frozen VLM, multi-layer mid-depth tap, RMSNorm + zero-init gate, Perceiver-resampler connector.

---

## 7. Full reference list (arXiv · code)

**Closest analogs:** Bernini 2605.22344 · HunyuanVideo 2412.03603 ([code](https://github.com/Tencent-Hunyuan/HunyuanVideo)) · UniFusion 2510.12789 · Wan 2503.20314 ([code](https://github.com/Wan-Video/Wan2.1)) · MindOmni 2505.13031 ([code](https://github.com/TencentARC/MindOmni)) · Think-Then-Generate 2601.10332 ([code](https://github.com/zhijie-group/Think-Then-Generate)) · ThinkAct 2507.16815 · GR00T N1 2503.14734 ([code](https://github.com/NVIDIA/Isaac-GR00T)) · ThinkJEPA 2603.22281 ([code](https://github.com/Hai-chao-Zhang/ThinkJEPA))

**Decoder-only encoder playbook:** LI-DiT 2406.11831 · Sana 2410.10629 ([code](https://github.com/NVlabs/Sana)) · Lumina-T2X 2405.05945 / Lumina-Next 2406.18583 ([code](https://github.com/Alpha-VLLM/Lumina-T2X)) · Playground v3 2409.10695 · ELLA 2403.05135 ([code](https://github.com/TencentQQGYLab/ELLA)) · LaVi-Bridge 2403.07860 · Decoder-only-T2I study 2506.08210 · Movie Gen 2410.13720 · Step-Video-T2V 2502.10248 · Kolors ([code](https://github.com/Kwai-Kolors/Kolors)) · LLM4GEN 2407.00737 · SUR-adapter 2305.05189

**Length control:** s1 2501.19393 ([code](https://github.com/simplescaling/s1)) · DEER 2504.15895 · ThinkBrake 2510.00546 · ThinkLess 2505.15684 · Chain of Draft 2502.18600 · TALE 2412.18547 ([code](https://github.com/GeniusHTX/TALE)) · NoThinking 2504.09858 · L1 2503.04697 · O1-Pruner 2501.12570 · Kimi k1.5 2501.12599 · DAST 2503.04472 · Concise-RL 2504.05185 · ShortCoTI 2510.05593

**Structured planners:** RPG 2401.11708 ([code](https://github.com/YangLing0818/RPG-DiffusionMaster)) · GoT 2503.10639 ([code](https://github.com/rongyaofang/GoT)) · GoT-R1 2505.17022 · T2I-R1 2505.00703 · ImageGen-CoT 2503.19312 · Image-Generation-CoT 2501.13926 · Free-Bloom 2309.14494 · DirecT2V 2305.14330 · LVD 2309.17444 · VideoDirectorGPT 2309.15091 · VideoTetris 2406.04277 · DreamRunner 2411.16657 · Vlogger 2401.09414 · VideoStudio 2401.01256 · Anim-Director 2408.09787

**Reasoning-as-representation:** ECoT-Lite 2505.08243 · COCONUT 2412.06769 · Layer-by-Layer 2502.02013 · Platonic Representation 2405.07987 · ECoT 2407.08693
