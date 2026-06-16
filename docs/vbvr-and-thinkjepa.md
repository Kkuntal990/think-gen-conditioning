# VBVR benchmark & thinkJEPA — tasks, I/O, baselines (2026-06-13)

From direct reads of the VBVR paper (arXiv:2602.20159) and thinkJEPA
(arXiv:2603.22281). Numbers are as extracted from the papers — re-verify exact
figures against the PDFs before citing in writing.

## VBVR — what it is

"Very Big Video Reasoning": a benchmark that treats **video generation as a
reasoning act**. Premise: video-gen models chase visual realism, not reasoning;
video uniquely grounds reasoning in spatiotemporally consistent environments
(continuity, interaction, causality). Scale: **200 tasks, ~2.0M images, ~1.0M
videos, 1M training samples** (~1000× prior video-reasoning benchmarks).

### Task taxonomy — 5 cognitive faculties, ~200 tasks
(150 public + 50 reserved for the leaderboard)

| Faculty | Gist | Example task families |
|---|---|---|
| Perception | immediate sense data | edge detection, shape/color recognition |
| Transformation | simulate spatio-temporal change | mental rotation, shape morphing |
| Spatiality | 3D-world intuition | grid navigation, path planning, maze-solving |
| Abstraction | infer & apply rules | Raven's matrices, pattern/symmetry completion |
| Knowledge | propositional/innate truths | object permanence, physics, domain facts |

Concrete tasks: G-3 Stable Sort, G-15 Grid Avoid Obstacles, G-45 Key-Door
Matching (find colored key → navigate to matching door), O-49 complete a
symmetric pattern, etc.

### Input / output (per sample)
- **Input:** `first_frame.png` (initial scene state) **+** `prompt.txt` (text
  instruction stating the reasoning objective).
- **Expected output:** `ground_truth.mp4` (the full solution *trajectory* — the
  reasoning playing out over time) **+** `final_frame.png` (target end state).
- 5 samples per test task.

So the model task is **image + text → video** where the video must *enact the
correct reasoning*, not merely look realistic.

### VBVR-Bench scoring
- **Deterministic, task-specific rule-based scorers** (no LLM/VLM judge). E.g.
  G-45 = target-ID accuracy 30% + path validity (no wall hits) 30% + path
  efficiency vs optimal BFS 20% + animation quality 20%.
- Splits: **In-Domain** (50 tasks, unseen configs of seen families) and
  **Out-of-Domain** (50 entirely novel families → transfer). 100 tasks × 5
  samples = 500 instances/split.
- Headline = **Overall mean_score** aggregating the 5 categories; validated to
  correlate with humans at Spearman ρ > 0.9.

### Published baselines (paper Table 3, Overall / ID / OOD)
| Model | Overall | ID | OOD |
|---|---|---|---|
| Human | 0.974 | 0.960 | 0.988 |
| **VBVR-Wan2.2 (trained on VBVR)** | **0.685** | 0.760 | 0.610 |
| Sora 2 | 0.546 | 0.569 | 0.523 |
| Veo 3.1 | 0.480 | 0.531 | 0.429 |
| Runway Gen-4 Turbo | 0.403 | 0.392 | 0.414 |
| **Wan2.2-I2V-A14B (base)** | 0.371 | 0.412 | 0.329 |
| Kling 2.6 | 0.369 | 0.408 | 0.330 |
| LTX-2 | 0.313 | 0.329 | 0.297 |
| CogVideoX-1.5 | 0.273 | 0.283 | 0.262 |
| HunyuanVideo | 0.273 | 0.280 | 0.265 |

Key reads: **Wan2.2-I2V-A14B is the strongest *open* base (0.371)**; fine-tuning
it on VBVR (= the `VBVR-Wan2.2` reference) lifts it to **0.685 (+84.6%)**,
beating Sora 2 / Veo 3.1. TI2V-5B is **not** in the table — A14B is the
authors' chosen baseline. Scaling 0→500K samples drove ID 0.412→0.760
(plateau ~400K). Stated principle: **"controllability before reasoning"** —
scene/layout stability is prerequisite to verifiable reasoning.

## thinkJEPA (arXiv:2603.22281) — model + I/O

- **Architecture:** a **V-JEPA latent world model** + a **VLM "thinker" branch**
  (Qwen3-VL Thinking). Dense branch (32 frames) → V-JEPA latent tokens; sparse
  branch (8 frames) → VLM semantic features; VLM features injected into the
  JEPA predictor via layer-wise **FiLM** modulation (hierarchical pyramid).
- **Input:** a video clip (dense 32-frame + uniform 8-frame views).
- **Output:** predicted **future latent tokens** in V-JEPA representation space →
  a task head → **3D hand-trajectory predictions** (no pixels generated).
- **Task / eval:** 3D hand-trajectory forecasting from egocentric video
  (EgoDex, EgoExo4D); metrics ADE / FDE / accuracy, latent L2 / cosine,
  recursive rollout at horizons {4,8,16,32}.
- Reasoning comes from the **VLM**, injected into JEPA's **latent forecasting**
  interface (JEPA itself isn't the reasoner).

## I/O contrast — thinkJEPA vs think-gen (this project)

| | thinkJEPA | think-gen (VBVR + WAN) |
|---|---|---|
| Input | video clip | first-frame image + text instruction |
| Reasoning substrate | predict **future latents** (V-JEPA space) | **generate pixel video** (WAN) |
| Output | latent tokens → 3D hand trajectory | a watchable video enacting the reasoning |
| Verifiable? | indirectly (trajectory error vs GT) | **directly** — VBVR rule-scorers check the pixels |
| Role of VLM | "thinker" guiding the JEPA predictor (FiLM) | (planned) "thinker" conditioning WAN generation |

The project's bet: swap JEPA's **abstract latent prediction** for WAN's
**explicit video generation**, so the reasoning is realized in rule-checkable
pixels (VBVR-Bench) rather than a latent forecast. Both keep a VLM as the
reasoning guide; the difference is *generate* vs *predict-latents*.

## Implication for our baseline

The paper's own baseline IS the `VBVR-Wan2.2` reference (Wan2.2-I2V-A14B,
dual-LoRA) at 0.685 — the SOTA open number with a leaderboard. Mirroring it
gives a directly-comparable baseline; our TI2V-5B full-FT path would be an
uncharted variant with no reference point.

## Model landscape — what the field actually uses (survey, 2026-06-13)

PhyGround (arXiv:2605.10806) benchmarks 8 text+image→video models on physical
reasoning (1–5 human-aligned scale) — the practical model set the 2024–2026
literature uses:

| Model | PhyGround | Note |
|---|---|---|
| **Wan2.2-27B-A14B** | **3.28** | best open; ties closed Veo-3.1; the VBVR reference base |
| Veo-3.1 (closed) | 3.28 | not fine-tunable |
| OmniWeaving | 3.10 | |
| Cosmos-Predict2.5-14B | 2.91 | |
| LTX-2.3-22B | 2.69 | |
| **Wan2.2-TI2V-5B** | 2.63 | our secondary; the VideoRLVR RL base |
| Cosmos-Predict2.5-2B | 2.58 | |
| LTX-2-19B | 2.56 | |

Takeaways (all 3-0 verified):
- **A14B materially beats TI2V-5B on physical reasoning (3.28 vs 2.63)** and is
  the only open model tying the best closed model. Wan2.2 appears in every
  physical-reasoning benchmark (PhyGround, MME-CoF) — the field default.
- **MME-CoF** (arXiv:2510.26802): current video models are *not* reliable
  zero-shot reasoners (fail long-horizon causal / strict-geometric) → fine-tuning
  the reference is the right move, not zero-shot prompting.
- **VideoRLVR** (Microsoft, arXiv:2605.15458): SDE-GRPO + dense rule-based
  rewards + Early-Step Focus on **Wan2.2-TI2V-5B** → our later RL stage has a
  proven recipe, and TI2V-5B is its base (relevant if RL is near-term).
- **V-JEPA 2** (arXiv:2506.09985): prediction in latent space, no pixels →
  does not fit VBVR's image+text→video task (confirms the generate-vs-predict
  distinction from the thinkJEPA contrast above).

Ranked recommendation for VBVR @ 4×A100-80GB, ≤8B trainable:
1. **Wan2.2-I2V-A14B + dual high/low-noise LoRA** (DiffSynth) — the reference;
   SOTA + leaderboard-comparable; LoRA ≈1e8 params/adapter ≪ cap (two adapters
   trained sequentially, split at timestep boundary 0.358). **Default.**
2. **Wan2.2-TI2V-5B full-FT** — cheaper, full FT, and the VideoRLVR RL base;
   pick if RL is the near-term priority. Lower physical-reasoning ceiling.
3. Others (CogVideoX-I2V, HunyuanVideo-I2V, LTX, Cosmos) underperform Wan2.2 on
   PhyGround and/or weren't fully verified for fit — not recommended.

Caveats: the A14B "80 GB single-GPU inference" and VideoRLVR "beats all
baselines" claims were *refuted* in verification; LoRA param/VRAM figures are
calculated, not measured — confirm on the smoke run.
