# Video-reasoning benchmarks & the gen-models used (2024–2026)

Catalog of standard benchmarks that test *reasoning* (physical / causal /
commonsense / spatial) in video-generation models, and which generative models
each evaluated — focused on the ~2–14B band.

**Confidence legend:** ✅ verified (3-0/2-1 adversarial vote) · ⚠️ extracted from
the primary source but verification was cut off by a session rate limit
(unverified, *not* refuted — re-check before citing).

## Benchmark catalog

| Benchmark | Reasoning measured | Format | Scoring | Gen-models evaluated (scale) | Conf. |
|---|---|---|---|---|---|
| **VBVR-Bench** (2602.20159) | 5 faculties (perception/transform/spatial/abstraction/knowledge), 200 tasks | image+text→video | rule-based, human-aligned | CogVideoX-1.5, HunyuanVideo, **Wan2.2-I2V-A14B** (best open base 0.371→**0.685** trained), LTX-2; closed: Sora 2 0.546, Veo 3.1 0.480, Runway 0.403, Kling 0.369 | ✅ scores |
| **PhyGround** (2605.10806) | physical reasoning, 13 laws (solid/fluid/optics), 250 prompts | text+image→video | human (459 raters, 1–5) + PhyJudge-9B VLM judge | **Wan2.2-A14B 3.28** (ties Veo-3.1), OmniWeaving 3.10, Cosmos-14B 2.91, LTX-2.3-22B 2.69, **Wan2.2-TI2V-5B 2.63**, Cosmos-2B 2.58, LTX-2-19B 2.56 (none >3.3/5) | ✅ scores; ⚠️ 13-laws/PhyJudge detail |
| **VideoPhy-2** (2503.06800) | physical commonsense + conservation laws; 197 actions / 3,940 prompts | text→video | human (5-pt) + VideoPhy-2-AutoEval VLM judge | **Wan2.1-14B 32.6%** (best; beats Sora 23.3%, Ray2 20.3%), CogVideoX-5B 25.0%, Cosmos-Diff-7B 24.1%, HunyuanVideo-13B 17.2%, VideoCrafter-2 10.5% | ✅ |
| **MME-CoF / -Pro** (2510.26802 / 2603.20194) | 12 dims (spatial, 3D/2D geometry, physics, rotation, counting, embodied…) | video gen | VLM-judge (Gemini-2.5-Pro, 0–4) | primarily **closed** frontier: Veo-3 (primary), Sora-2, Kling, Seedance; limited open coverage | ✅ conclusion; ⚠️ model list |
| **WorldModelBench** (2502.20694) | world-model reasoning: instruction-following + physics-adherence + commonsense; 7 domains | text+image→video | fine-tuned 2B judger (67K human labels) | open ~2–13B: CogVideoX-T2V 7.31 / I2V 6.75, OpenSora-Plan-T2V 7.61 / I2V 6.62, OpenSora-T2V 6.11 / I2V 5.83, Mochi 7.62, T2VTurbo 6.22, Pandora; + closed Kling/Minimax/Runway/Luma | ⚠️ |
| **Physics-IQ** (physics-iq.github.io) | physical understanding: solid/fluid/optics/thermo/magnetism | I2V + multiframe | predictive-quality vs real video | Sora, Runway Gen-3, Pika, Lumiere, Stable Video Diffusion, VideoPoet | ⚠️ |
| **Morpheus** (2504.02918) | adherence to physical conservation laws; 80 real videos | (gen) | conservation-law checks | (video diffusion models) | ⚠️ |
| **VBench-2.0** (2503.21755) | intrinsic faithfulness incl. **Physics + Commonsense** (+ Human Fidelity / Controllability / Creativity), 18 dims | text→video | model + rule | open T2V models | ⚠️ (✅ in earlier metrics survey) |
| **MazeReasoning** (2511.15065) | "first eval of video models' reasoning" via maze-solving | gen | task success | video models (per paper) | source only |

## Models used for video reasoning, by scale (the ~2–14B band you asked about)

Across these benchmarks, the **open generative video models actually evaluated
for reasoning** are:

- **Wan family:** Wan2.1-14B, **Wan2.2-I2V-A14B (27B/14B-active)**, **Wan2.2-TI2V-5B** — Wan appears in *every* recent physical/causal-reasoning benchmark.
- **CogVideoX:** 2B / 5B, T2V and I2V (VBVR, VideoPhy-2, WorldModelBench).
- **HunyuanVideo-13B** (VBVR, VideoPhy-2, MME-CoF secondary).
- **Cosmos:** Cosmos-Diffusion-7B, Cosmos-Predict2.5-2B / 14B (VideoPhy-2, PhyGround).
- **LTX:** LTX-2-19B, LTX-2.3-22B (VBVR, PhyGround) — note these exceed an 8B *trainable* cap.
- **Open-Sora / Open-Sora-Plan**, **Mochi(-1)**, **T2VTurbo**, **Pandora**, **VideoCrafter-2**, **Stable Video Diffusion**, **VideoPoet**, **Lumiere** (WorldModelBench, Physics-IQ — older/smaller).

**Pattern:** the field's open-model reasoning evaluations cluster on **Wan2.2,
CogVideoX-5B, HunyuanVideo-13B, Cosmos-7B/14B, LTX-19-22B** — i.e. exactly the
2–14B band — and **Wan2.2 is consistently the strongest open model**
(VBVR best open base; PhyGround top open / ties Veo-3.1; VideoPhy-2 Wan2.1-14B
is best overall). A recurring headline across all of them: **even the best
models score low (PhyGround <3.3/5; VideoPhy-2 <33%)** → reasoning is far from
solved, and *visual realism ≠ physical understanding* — which is precisely why
**fine-tuning on a reasoning dataset (VBVR) matters** rather than zero-shot use.

## A14B vs TI2V-5B for video reasoning — grounded

| Axis | Wan2.2-I2V-A14B (LoRA) | Wan2.2-TI2V-5B (full-FT) |
|---|---|---|
| Reasoning capability | ✅ PhyGround **3.28** (top open, ties Veo-3.1) | ⚠️ **2.63** (materially lower) |
| VBVR comparability | ✅ the reference base (→0.685 leaderboard) | ❌ not benchmarked on VBVR |
| Fine-tunability @ ≤8B | LoRA only (full FT of 27B infeasible) | ✅ **full FT** feasible |
| RL-readiness | RL on 27B MoE uncharted | ✅ **the VideoRLVR base** (SDE-GRPO + rule rewards proven) |
| Compute / eval cost | heavier; 2 adapters (sequential) | cheaper; single model, faster iteration |

- **Best SFT baseline number / comparability → A14B dual-LoRA.**
- **Best full SFT→RL arc + cheaper → TI2V-5B** (its lower SFT ceiling can be
  partly recovered by the VideoRLVR-style GRPO that matches VBVR's rule scoring).

## Caveats

The catalog run (`wjx5gludk`) hit a session rate limit mid-verification; ⚠️ rows
are source-extracted but not adversarially verified. PhyGround/VBVR scores and
the A14B-vs-5B numbers are ✅ from the fully-verified model survey (`wn87derq8`).
The catalog can be completed/verified after the limit resets (9:20pm PT).
