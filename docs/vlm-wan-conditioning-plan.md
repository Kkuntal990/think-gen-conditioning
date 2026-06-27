# Experiment plan — VLM-conditioned WAN for video reasoning (ThinkJEPA → think-gen)

**Status: design (2026-06-16); IMPLEMENTED through feature extraction (2026-06-27).**
This is the first *novel* experiment
on top of the measured Wan2.2-TI2V-5B VBVR baseline (Phases 0–5). It adapts
**ThinkJEPA (arXiv:2603.22281)** — a VLM "thinker" conditioning a latent world
model — by **replacing the JEPA predictor with the WAN video-generation DiT** as
the reasoning substrate, so the reasoning is realized in **rule-checkable pixels**
(VBVR-Bench) instead of a latent forecast. Source research for every claim below:
the four agent briefs summarized in this doc + [`vbvr-and-thinkjepa.md`](vbvr-and-thinkjepa.md),
[`wan-stack-research.md`](wan-stack-research.md), [`video-reasoning-benchmarks.md`](video-reasoning-benchmarks.md).

> **Implementation update (2026-06-27)** — built end-to-end through the data stage
> (run log: [`../experiments.md`](../experiments.md)). Four deliberate deviations
> from the plan below: (1) the frozen VLM is **Qwen3-VL-8B-Thinking** (d_vlm 4096),
> not 4B — a stronger reasoner; (2) the tap is **`multi_with_final`** (the final
> layer IS included, per owner request) rather than `multi_no_final`; (3) features
> are cached as a **two-stage v2 layout** — a prefill view (image+instruction+first-16
> think) and a post-gen window (last-768 think), tagged by a `stage_mask`, with
> `</think>` forced at a 512 thinking-budget via vLLM; (4) the conditioned run uses
> **LoRA** (rank 32 on the DiT q,k,v,o,ffn.0,ffn.2 @ lr 1e-4) + trained connector +
> gated branches (~670M trainable) — matched to the **0.5704 LoRA baseline** — rather
> than full fine-tuning. The connector adds a learned stage embedding to read v2.
> Everything else (frozen VLM + trained connector, gated decoupled cross-attn,
> multi-layer features, SFT→RL) matches the plan.

---

## TL;DR — recommendation

**Build "Approach B": soft, multi-layer VLM conditioning injected into WAN's
per-block cross-attention, frozen VLM + trained connector, SFT then verifiable RL.**

The research collapses the design in a way that makes this the clear pick:

1. **The injection *operator* barely matters.** ThinkJEPA's own ablation (Table 8):
   FiLM 0.0706 ≈ cross-attn 0.0707 ≈ AdaLN 0.0708. So we should pick the operator
   that is *cheapest to wire into WAN*, not chase the "best" one.
2. **The *feature source* is the whole game.** ThinkJEPA Table 4: all-layers
   **0.061** vs single (last or mid) **~0.128** — ~2× better; ViT tokens **and**
   LM hidden states are both needed (strong synergy, Table 2). The broader T2I/video
   literature agrees the **final layer is over-specialized** and you want mid-to-late
   / multi-layer features.
3. **WAN already exposes the cheap operators.** TI2V-5B has AdaLN modulation
   (`[B,6,3072]` per block) *and* umT5 cross-attention in all 30 blocks; DiffSynth
   even carries a dormant dual cross-attn branch (`k_img/v_img`) we can repurpose.
   ⇒ token-concat into the cross-attn context is a ~3-touch-point change.
4. **The headroom is exactly our two levers.** VBVR's SOTA 0.685 was **pure
   conditional-gen SFT — no VLM, no CoT, no RL** — and data scaling **plateaus
   ~200K** with a persistent ~15% ID→OOD gap. So *more data* is spent; **VLM
   conditioning + verifiable RL** are the untouched generalization levers.
5. **The RL stage is a near drop-in.** VideoRLVR (arXiv:2605.15458, Microsoft) does
   SDE-GRPO with verifiable rewards on the **same base model (Wan2.2-TI2V-5B)** and
   already transfers to VBVR-OOD (60.2% vs 26.2%).

We keep **Approach A (hard-prompt CoT)** as the fast control/lower-bound and ship
it first; we keep **Approach C (AdaLN-FiLM)** as the literal-ThinkJEPA simplest-surgery
fallback; **Approach D (spatial plan-latent)** is a per-faculty booster for spatial
tasks, deferred. Details, pros/cons, and the decision matrix below.

---

## 1. What we are translating (ThinkJEPA → think-gen)

| | ThinkJEPA (2603.22281) | think-gen (this experiment) |
|---|---|---|
| Reasoning substrate | V-JEPA predictor (latent forecast) | **WAN TI2V-5B DiT (pixel video)** |
| Thinker | Qwen3-VL-Thinking (frozen) | Qwen2.5-VL-7B (in-house) → optional Qwen3-VL-Thinking |
| Feature source | ViT tokens (~480) **+** LM hidden states from 8 layers {0,4,8,12,16,20,24,27} | same idea: ViT + multi-layer LM states |
| Connector | per-layer MLP adapters → pooled → per-block FiLM γ/β | MLP/resampler → cross-attn tokens (operator TBD, ≈interchangeable) |
| Signal type | **continuous hidden states** ("AR tokens" = cached LM activations, *no decoded CoT*) | continuous (Approach B) vs decoded CoT (Approach A control) |
| Trained | predictor + adapters + FiLM heads (VLM & JEPA frozen) | connector + DiT-LoRA / cross-attn (VLM frozen) |
| Verification | trajectory error (indirect) | **VBVR rule-scorers on pixels (direct)** |

**The bet:** swap JEPA's abstract latent prediction for WAN's explicit generation so
correctness is checkable in pixels by VBVR-EvalKit, while keeping ThinkJEPA's proven
recipe: *a frozen reasoning-VLM's multi-layer features conditioning a generative substrate.*

---

## 2. The substrate: where conditioning can enter WAN TI2V-5B

From a code-level read of Wan2.2 / DiffSynth (Agent B). DiT: **dim 3072, 30 blocks,
24 heads, head_dim 128, ffn 14336, in/out_dim 48, patch (1,2,2)**. For 384²×61, the
Wan2.2 VAE (stride 4×16×16) → latent (16,24,24) → patchify → **~2304 tokens × 3072**
(token count inferred arithmetically, not line-confirmed).

| # | Entry point | Mechanism (confirmed from code) | Fit for a VLM *token sequence* |
|---|---|---|---|
| (a) | **Cross-attn K/V context** | umT5 4096 → MLP → 3072, consumed as cross-attn K/V in **every** block. Add `Linear(d_vlm→3072)` + concat VLM tokens. | ✅ **best & cheapest** — preserves sequence, every block sees it |
| (b) | **Decoupled cross-attn** (IP-Adapter) | Parallel cross-attn per block, summed with a learnable gate. DiffSynth's dormant `k_img/v_img` branch is a ready template. | ✅ more isolation/stability, more params |
| (c) | **AdaLN modulation** | `modulation:[B,6,3072]` (shift/scale/gate ×2) from timestep `e0`. Pool VLM→MLP→`[B,6,3072]`, add to `e0` (= FiLM). | ⚠️ global only — loses sequence/spatial detail |
| (d) | **Channel-concat to latent** | TI2V's own image cond is a **masked first-frame latent blend** (z_dim 48 = in_dim 48), *not* concat, *no CLIP*. True concat ⇒ widen `patch_embedding` Conv3d. | ❌ heaviest retrofit; only for *spatial* signals (Approach D) |

DiffSynth plumbing: `--extra_inputs` **passes unknown keys straight through** to the
forward, so getting a custom tensor to the DiT is ~1 touch point; the real work is the
**connector + the attention edit in `wan_video_dit.py`** (~3 touch points total).

---

## 3. What the literature tells us (the priors that decide the design)

**Operator is ~irrelevant; feature source dominates.** (ThinkJEPA Tables 4 & 8.)
→ Choose the WAN-native cheap operator (a); invest in the feature extractor.

**Layer choice — never the final layer.**
- ThinkJEPA & Playground v3 (arXiv:2409.10695): **multi-layer fusion wins** (Playground
  pairs DiT block *i* with LLM layer *i*; "knowledge spans all layers").
- LI-DiT (2406.11831) & HunyuanVideo (2412.03603, `num_hidden_layers_to_skip=2`)
  independently converge on the **third-to-last** single layer.
- LLM2CLIP (2411.04997): raw final-layer Llama embeddings = **5.2%** retrieval (worse
  than CLIP's 25.2%) — the next-token objective makes them non-discriminative.
- Probing (2404.07066, 2412.09563) + tuned-lens (2303.08112): **bell-shaped, mid-to-late
  peak**, declining toward the final layer.
- **Unified prior: multi-layer fusion (ThinkJEPA-style) if affordable; else third-to-last.
  Never the last layer raw.**

**Stability / connector recipe (decoder-LLM features → DiT cross-attn):**
- **Renormalize** decoder-LLM features (Sana 2410.10629: RMSNorm→var 1.0 + ~0.01
  learnable scale) — the documented NaN-loss cure for variance mismatch.
- **Bidirectional token refiner** over causal MLLM features (HunyuanVideo, LI-DiT) so
  per-token reasoning embeddings are globally informed.
- **Frozen LLM + trained connector** is the dominant, cheapest pattern (ELLA, IP-Adapter,
  Playground v3, MetaQueries).
- **Resample to a fixed token budget** (ELLA TSC → 64; IP-Adapter → 4–16; Q-Former → 32;
  Flamingo Perceiver → 64) when grafting onto a frozen backbone; **timestep-aware**
  connector (ELLA's AdaLN TSC) helps a standalone resampler.

**Soft vs hard conditioning:** continuous hidden states preserve the VLM's reasoning;
decoded-text captions are a lossy bottleneck but robust. **No head-to-head soft-vs-hard
ablation exists for *video*** — a genuine, publishable gap we can fill on VBVR-Bench.
(On-topic, paywalled: IEEE 11095434, "Using Instruction-Following LLM Hidden States as
Conditioning for Video Diffusion Model" — worth a targeted follow-up.)

**Methodology priors:** VBVR's "controllability before reasoning" (keep scene/layout
stable or intermediate states aren't verifiable); reward **enacted-pixel correctness
(outcome)**, not the CoT (process) — every successful result (VBVR, VideoRLVR, Wan-R1)
uses verifiable outcome rewards and **no rewarded thinking**; learned reward models
**fail catastrophically** (Wan-R1 2603.27866) → use rule-based verifiable rewards only.

---

## 4. The candidate approaches (multiple, with pros/cons)

### Approach A — Hard-prompt CoT (text bottleneck) · *control / quick win*
VLM reads `(first_frame + instruction)`, "thinks", and emits a **textual** reasoning
plan / enriched caption → fed to WAN through the normal umT5 path. **No architecture change.**

- **Pros:** zero DiT surgery; runs on the *existing* baseline job today; interpretable;
  a strong control to attribute any gain from B/C to *continuous* conditioning; may itself
  lift the score (better prompts); the LLM-as-director lineage (VideoDirectorGPT, LVD) shows
  text plans help.
- **Cons:** lossy text bottleneck; umT5 (a 512-token T5 encoder) likely mis-parses long
  CoT; throws away the VLM's continuous reasoning; not the ThinkJEPA mechanism; ceiling-limited.
- **Verdict:** ship first as the lower-bound and ablation anchor; not the headline method.

### Approach B — Soft multi-layer conditioning into cross-attention · **RECOMMENDED**
Frozen VLM → tap **ViT visual tokens + multiple LM layers** (mirror ThinkJEPA's two-stream
pyramid; e.g. ~8 evenly-spaced layers, **excluding the final**) → **connector** (per-layer
MLP → RMSNorm→var1 + 0.01 scale → optional bidirectional refiner → resample to ~64–256
tokens) → **concat to the umT5 cross-attn K/V** in every WAN block (entry point a). Train
the connector + (LoRA on the DiT / the new cross-attn projections); VLM frozen.

- **Pros:** faithful to ThinkJEPA's *proven* lever (multi-layer continuous features);
  operator is WAN-native and cheap (no per-block module if we concat); frozen VLM = cheap +
  portable; preserves the VLM's reasoning; keeps the base umT5 path intact (training stability);
  sequence-level signal can carry spatial/temporal plan; sets up the RL stage cleanly; the
  soft-vs-hard-for-video novelty is built in (vs Approach A).
- **Cons:** real DiFFSynth surgery (connector + `wan_video_dit.py` cross-attn edit);
  scale-mismatch instability risk (mitigated: RMSNorm); risk the DiT ignores the new tokens
  (mitigated: zero-init gate / decoupled branch b); must choose layers/token-count (ablate).
- **Verdict:** **the headline method.** Start with concat (a); fall back to decoupled (b) if
  the model under-attends to the VLM tokens.

### Approach C — AdaLN / FiLM global modulation · *literal-ThinkJEPA, simplest surgery*
Pool VLM features → MLP → `[B,6,3072]`, **add to WAN's `e0`** (the timestep AdaLN tensor).

- **Pros:** literally ThinkJEPA's FiLM operator; **smallest** code change (one tensor add);
  tiny param count; very stable; a clean isolated ablation of "does *global* reasoning
  modulation help?".
- **Cons:** global per-channel signal only — **cannot carry spatial/sequential plan**; likely
  too weak alone for Spatiality/Transformation tasks (maze, grid, path); ThinkJEPA's FiLM
  worked on a *small latent* predictor — WAN is a large *spatial* DiT, so the same operator
  may under-deliver here.
- **Verdict:** implement alongside B as the cheap modulation ablation; not expected to win alone.

### Approach D — Spatial "plan-latent" channel-concat (ControlNet/I2V-style) · *per-faculty booster, deferred*
A head (VLM-driven or small predictor) emits a **spatial map** (goal heatmap, path/occupancy
mask, or predicted final-frame latent) → masked-blend / channel-concat into the noisy latent
(entry point d), reusing TI2V's first-frame conditioning machinery.

- **Pros:** spatially grounded — strongest for Spatiality/Transformation (path planning, mazes,
  rotation); reuses the existing latent-blend path; the intermediate map is itself verifiable.
- **Cons:** needs a spatial-prediction head **and a supervision target** (where does the GT
  map come from? VBVR gives `final_frame.png` — usable for some tasks only); true channel-concat
  ⇒ widen `patch_embedding` (heaviest retrofit); narrow / per-faculty, not general.
- **Verdict:** defer; revisit if B/C plateau on spatial faculties. Could combine with B (B for
  semantics + D for spatial) as an advanced variant.

### Decision matrix

| Criterion | A (CoT text) | **B (soft x-attn)** | C (FiLM) | D (plan-latent) |
|---|---|---|---|---|
| Faithfulness to ThinkJEPA | ✗ | ✅✅ | ✅ (operator) | ✗ |
| Engineering cost | none | medium | **low** | high |
| Expressiveness (seq/spatial) | low | **high** | low (global) | high (spatial) |
| Training stability | high | medium (RMSNorm) | **high** | medium |
| Generality across 5 faculties | medium | **high** | medium | low (spatial) |
| RL-stage readiness | ✅ | ✅ | ✅ | ✅ |
| Novelty (publishable) | low | **high** (soft-vs-hard for video) | medium | medium |
| Expected headline gain | low | **high** | low–med | med (spatial only) |

---

## 5. Design decisions for the recommended Approach B

1. **VLM (thinker).** Default **Qwen2.5-VL-7B-Instruct** — already in the team's
   toolchain (the RL repo handles its vision tokens/embeddings), frozen. *Option:* upgrade
   to **Qwen3-VL-Thinking** (what ThinkJEPA used) for true reasoning-tuned activations —
   decision to confirm with owner (introduces a new dependency).
2. **Thinking mode.** If on Qwen3-VL-Thinking, run in thinking mode and **tap hidden states
   over the thinking tokens** (ThinkJEPA's "AR tokens") — continuous, *not* decoded CoT.
   On Qwen2.5-VL, use the instruction+image hidden states directly.
3. **Layers.** Multi-layer fusion (ThinkJEPA): ~8 evenly-spaced LM layers **excluding the
   final**, plus ViT visual tokens. *Single-layer fallback:* third-to-last. **Ablate layer set.**
4. **Connector.** Per-layer `Linear(d_vlm→3072)` → **RMSNorm→var 1.0 + 0.01 learnable scale**
   (Sana) → optional **bidirectional token refiner** (HunyuanVideo) → resample to ~64–256
   tokens (Perceiver/Q-Former, or simple pooling à la ThinkJEPA). Consider **timestep-aware**
   (ELLA AdaLN-TSC) since WAN's cross-attn token budget is fixed.
5. **Injection.** Concat connector tokens to umT5 cross-attn K/V in all 30 blocks (a). If
   under-attended, switch to **decoupled cross-attn with a zero-init gate** (b), reusing the
   dormant `k_img/v_img` template.
6. **What trains.** Connector (+ new cross-attn proj). DiT: start **LoRA** (cheap, isolates the
   conditioning effect; mirrors VBVR's recipe), escalate to full-FT only if needed (5B fits
   4×A100-80GB ZeRO-3 per the baseline). VLM frozen throughout.

---

## 5a. The VLM planning prompt — design & provenance

The frozen VLM is fed the **first frame + VBVR `prompt`** wrapped in a planning
instruction (in `src/think_gen/conditioning.py`, variant `PLANNING`):

> **System:** *You are an expert visual-reasoning planner. You see the FIRST FRAME
> of a video and a task. Reason step by step about how the scene must evolve to
> solve it: identify the goal and the constraints (walls, rules, object
> identities), the ordered trajectory of motion and interactions, and the exact
> final configuration. Keep the scene layout and object identities consistent
> throughout.*
> **User:** `[first_frame]` *Task: {prompt}\nThink through the full solution, then
> state (1) the ordered sequence of moves or changes and (2) the final configuration.*

**Is this wording from a paper? No — it is ours.** A 3-agent literature sweep
(2026-06) across the LLM-as-director lineage, reason-then-generate/CoT methods,
and embodied/world-model planners established:

1. **No canonical "planning prompt for video generation" exists.** Survey
   arXiv:2506.10016 explicitly names *"what constitutes a thought/plan for video"*
   an open problem; every method rolls its own prompt and they disagree on the
   plan's representation (bbox trajectories vs keyframes vs prose subgoals vs code).
2. **Our parent, ThinkJEPA, uses a different prompt — `"Describe this video."`**
   (verified in their repo) over ~32 **observed** frames. It *describes* a seen
   video. We have only the **first frame**, so we **invert** it: plan the unseen
   trajectory. The departure is forced by our input, not stylistic.
3. **The structure is well-precedented in embodied/world-model planners**, just
   not under this name: Inner Monologue (arXiv:2207.05608) prompts *"Goal state is
   […]"* then ordered actions (= our final-state + ordered-trajectory); VLM-TAMP
   (arXiv:2410.02193) feeds *"a goal, the context, an image of the scene, and any
   planning constraints"* (= our goal + constraints + first-frame input); LLM+P
   (arXiv:2304.11477) hands the LLM an explicit goal-state. Each of our clauses
   maps to a VBVR-scored dimension (final-state ≈0.35, path/constraint validity,
   scene consistency).
4. **The output *schema* (boxes/JSON/prose — the literature's biggest
   disagreement) is moot for us**, because we tap **continuous hidden states** and
   never decode the plan. The prompt's only job is to drive a forward-planning,
   scene-grounded reasoning *state*; we therefore avoid the box-format/parsing
   fragility of GoT/LVD/VideoTetris.

**Positioning:** *first-frame → scene-grounded prose forward-plan → continuous
multi-layer features → video generator* sits in a gap between the first-frame
video planners (PIVOT/VLIPP/RoboEnvision — geometric/keyframe plans) and the
prose-plan video methods (VChain/VideoDirectorGPT — text-only input, decoded
text). Continuous-embedding consumption of a reasoning plan is itself rare (only
GoT, ThinkJEPA, VideoAuteur, MovieDreamer) — that is our novelty axis.

**Decision (2026-06):** keep the `PLANNING` prompt as the primary; retain
`description` (ThinkJEPA-style) and `minimal` as the soft-vs-hard ablation foils
already in the module. Two further literature-grounded variants (VChain-style
causal-future, DiffPhy-style physics) were considered and **deferred** — easy to
add later (same tap pipeline, swap the prompt string) if a faculty needs them.

## 6. Two-stage training plan (SFT → verifiable RL)

**Stage 1 — Conditioned SFT** (flow-matching, DiffSynth). Train connector + DiT-LoRA on VBVR
trajectory videos with VLM features as extra conditioning. Honor *controllability before
reasoning* (stable scene). Start on the existing **G-1 10k subset**, scale generators toward
the ~200K useful-data plateau. lr ~1e-5–1e-4 (LoRA), per-GPU batch 1 + grad-accum (DiffSynth
constraint), 384²/61. **Compare against the no-VLM baseline checkpoint** (Phase 4/5) — same
data, same steps — to isolate the conditioning effect.

**Stage 2 — SDE-GRPO RL** (VideoRLVR recipe; same base model). Policy = the WAN DiT velocity
field. Inject per-step Gaussian noise (ODE→SDE) for log-probs; PPO-clip + **KL to the SFT
reference**. **Verifiable dense decomposed rewards** built from VBVR-EvalKit task rules (partial
credit for intermediate structure). **Early-Step Focus** (optimize first ~10 of 20 denoising
steps — coarse layout/reasoning is set early). **Verifiable rewards only — no learned reward
model** (Wan-R1 warning). *Note:* VideoRLVR reimplements verifiers in-house; wiring VBVR-EvalKit
as the reward is **our integration** — budget for it.

**On rewarding CoT:** keep the headline reward on *enacted-pixel correctness* (field consensus).
Whether to additionally reward the VLM's CoT is **open / novel territory** — flag, don't assume.

---

## 7. Evaluation & ablations

- **Headline:** VBVR-Bench `mean_score` (In-Domain / Out-of-Domain / Overall) via VBVR-EvalKit,
  reusing `scripts/eval/run_vbvr_bench.py` (native-res harness). Context: VBVR-Wan2.2 A14B-LoRA = 0.685.
- **Core ablations** (all vs the no-VLM SFT baseline, same data/steps):
  1. **B vs A vs C** — soft multi-layer x-attn vs hard-prompt CoT vs global FiLM (isolates
     *continuous* and *sequence* value). *This is the soft-vs-hard-for-video result.*
  2. **Feature source** — all-layers vs third-to-last vs final; ViT+LM vs LM-only vs ViT-only
     (replicate ThinkJEPA's decisive ablations on a generative substrate).
  3. **Frozen vs LoRA VLM**; **token count** (32/64/256); **timestep-aware vs static connector**.
  4. **Per-faculty breakdown** (Perception/Transformation/Spatiality/Abstraction/Knowledge) and
     **ID vs OOD gap** — does conditioning close the ~15% generalization gap that data couldn't?
- **Supplementary (never headline):** VBench-2.0 (Physics/Commonsense), JEDi over FVD.
- **Reconcile the metric discrepancy:** "0.371 base" (abstract) vs "0.412 0K" (scaling table) —
  confirm which aggregation our EvalKit run reports *before* citing numbers.

---

## 8. Risks & open questions

- **Distribution shift / instability** feeding decoder-VLM states into WAN's umT5-trained
  cross-attn → mitigate with RMSNorm rescue + zero-init gate; watch for NaN loss early.
- **DiT under-attends to the VLM tokens** (concat path) → fall back to decoupled gated cross-attn.
- **Training VRAM/throughput** for conditioned 5B FT on 4×A100 still partly unmeasured (baseline
  Phase 4 will give the first real numbers) — connector + frozen 7B VLM add memory; consider
  **pre-extracting/caching VLM features** (ThinkJEPA does exactly this) to keep the VLM off the
  training GPUs.
- **Underspecified in ThinkJEPA** (verify against their repo `github.com/Hai-chao-Zhang/ThinkJEPA`
  before committing): exact loss composition; whether the pyramid is depth-aligned to blocks or
  pooled. Repo flags: `--thinkjepa_vlm_cond_mode film`, `--layers 0 4 8 12 16 20 24 27`,
  `--thinkjepa_vlm_source both`.
- **EvalKit-as-reward** is unproven integration work (VideoRLVR rolled its own verifiers).
- **CoT-reward for video** is genuinely novel — no prior evidence; treat as a research question.
- **Qwen3-VL-Thinking** introduces a new dependency; **owner decision** on VLM choice + on the
  Stage-1 compute budget (LoRA-DiT default vs full-FT) would finalize the recipe.

---

## 9. Phased build order (proposed)

1. **A (control)** — VLM CoT/caption → umT5 path on the existing baseline job. Cheap; gives the
   lower-bound and a prompt-quality signal. *(days)*
2. **VLM feature extractor + caching** — multi-layer ViT+LM dump for the VBVR subset; the
   connector module (project + RMSNorm + resample) as a standalone unit with tests. *(≈1 wk)*
3. **B (headline)** — wire connector → cross-attn concat in a DiffSynth fork; Stage-1 SFT on G-1
   10k; eval vs no-VLM baseline + A. **C (FiLM)** in parallel as the cheap ablation. *(≈1–2 wk)*
4. **Ablation sweep** (§7) + scale data toward ~200K if healthy. *(ongoing)*
5. **Stage-2 SDE-GRPO** with VBVR-EvalKit rewards (VideoRLVR-style). *(later milestone)*
6. **D (spatial)** only if B/C plateau on spatial faculties.

---

## References (by pillar)

- **ThinkJEPA** arXiv:2603.22281 · code github.com/Hai-chao-Zhang/ThinkJEPA — FiLM≈x-attn≈AdaLN
  (Tbl 8); all-layers≫single (Tbl 4); ViT+LM synergy (Tbl 2); frozen VLM, continuous (no CoT).
- **WAN** Wan2.2 tech report arXiv:2503.20314 · Wan2.2-TI2V-5B HF config · DiffSynth-Studio
  `diffsynth/models/wan_video_dit.py`, `examples/wanvideo/model_training/train.py` — dim 3072/30
  blocks/24 heads; AdaLN `[B,6,3072]`; per-block umT5 cross-attn; masked-blend I2V (z_dim 48).
- **VBVR** arXiv:2602.20159 · github.com/Video-Reason/VBVR-Wan2.2 + VBVR-EvalKit — 5 faculties,
  1M clips, rule-based scoring, ID/OOD; SOTA 0.685 = pure SFT (no VLM/CoT/RL); ~200K plateau.
- **RL** VideoRLVR arXiv:2605.15458 (same TI2V-5B base, SDE-GRPO, dense verifiable rewards,
  Early-Step Focus); Wan-R1 arXiv:2603.27866 (verifiable > learned rewards).
- **Conditioning lit** ELLA 2403.05135 · LI-DiT 2406.11831 · Sana 2410.10629 · Playground v3
  2409.10695 · HunyuanVideo 2412.03603 · IP-Adapter 2308.06721 · Flamingo 2204.14198 · BLIP-2
  2301.12597 · REPA 2410.06940 · LLM2CLIP 2411.04997 · probing 2404.07066 / 2412.09563 / tuned-lens
  2303.08112 · LLM-as-director VideoDirectorGPT 2309.15091 / LVD 2309.17444 · soft cond Emu2
  2307.05222 / Transfusion 2408.11039 / MetaQueries 2504.06256 / Bernini 2605.22344 · IEEE 11095434
  (paywalled, directly on-topic).
- **Context** MME-CoF 2510.26802 (video models weak zero-shot reasoners) · VR-Bench/Reasoning-via-
  Video 2511.15065 (SFT elicits maze reasoning; test-time scaling +10–20%) · PhyGround 2605.10806 ·
  V-JEPA 2 2506.09985.
