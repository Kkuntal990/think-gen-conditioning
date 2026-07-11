# RCA: why the VLM-conditioned LoRA run regressed (0.5508 vs 0.5704) — and what actually fixes it

*2026-07-08. Evidence: code audit of this branch, four literature sweeps (~25 primary
sources fetched), and cluster forensics on the real caches + trained checkpoint
(`/outputs/analysis/*.json`, scripts in `scripts/analysis/`). Supersedes the 2026-06-29
Tier-0 readout ("gates never opened") with a materially different causal story.*

## TL;DR

The VLM **is** sending valid tokens (task identifiable at 90–100% from the cached
features), and WAN **can** receive them (the decoupled cross-attn interface is
magnitude-viable). The run failed because of a **compound failure**:

1. **Gradient starvation (plumbing):** the scalar zero-init gate blocks every upstream
   gradient (`∂L/∂θ_upstream ∝ gate = 0`); the gate's own gradient is a noise-scale
   correlation. No literature case exists of this construction opening on a frozen
   backbone.
2. **Signal redundancy (physics):** text + first frame already determine the target
   video on VBVR, so even the tiny leaked gradient carried *negative* pressure — the
   branch's output is pure noise w.r.t. the loss, and the cheapest loss reduction is
   to **silence it**.
3. **Active muting (the new finding):** the trained connector is ~100× MORE collapsed
   than random init (per-clip output variation 23% → 0.21% of token norm). Training
   didn't fail to open the pathway — it actively closed it. Adam's update normalization
   turns even 1e-3-scale gradients into full-size steps in whatever direction is
   *consistent*, and the only consistent direction for a redundant noise branch is
   "emit a constant".
4. The −3.4% vs the LoRA baseline is the jointly-trained adapter (different
   optimization trajectory with 600M dead params + `find_unused_parameters`) plus a
   **constant 1–23%-of-attn_text bias vector** injected into 10 blocks (measured by
   the dose probe — larger than the Tier-0 estimate; a real distractor) — not
   evidence about VLM conditioning either way. **The core hypothesis was never
   tested.**

Consequence: fixing the gate init alone is **insufficient**. An opened gate attached to
a redundant signal gets re-muted through `k_vlm`/`v_vlm` instead. The fix must combine
(a) an unblocked gradient path, (b) informational pressure to use the VLM branch, and
(c) feature preprocessing that exposes the signal.

---

## 1. What the diagnostics established

### 1.1 The VLM features are valid and highly discriminative

`scripts/analysis/vlm_cache_stats.py` on 120 bench caches (24 tasks × 5 samples,
chance 4.2%), leave-one-out 5-NN on mean-pooled, **mean-centered** per-layer features:

| Region | best-layer kNN task accuracy |
|---|---|
| instruction tokens | **100%** |
| all regions pooled | 92.5% |
| image tokens | 90.8% |
| think (reasoning trace) | 90.8% |

So the caches carry near-perfect task identity — including the generated reasoning
region alone. **"Is our VLM sending valid tokens?" → yes.**

But the signal is buried:

- **Anisotropy** (expected for decoder LLMs — Ethayarajh'19; Godey'24): raw between-clip
  cosine 0.66–0.996, rising with depth; after mean-centering it drops to ~0.
- **Massive activations** (Sun et al. 2024; confirmed for Qwen-family in
  arXiv:2603.05498, and now in our own caches): top feature dim is **200–550× the
  median dim** in mid layers, with cross-clip coefficient of variation as low as
  0.007 — i.e. a huge **constant** vector rides on every token. Token |max| hits ~694
  at tap layer 30 vs RMS 8.3.
- Any dot-product op over the raw features (our `Linear(4096→3072)`, attention logits,
  cosine) is dominated by that constant direction. This is why everything downstream
  "looks collapsed" while the information is fully intact in a low-magnitude subspace.

### 1.2 The connector: not architecturally collapsed — actively muted by training

`scripts/analysis/connector_forensics.py`, same 24 bench caches, random-init vs
trained (`step-24000`):

| Connector output | Random init | Trained |
|---|---|---|
| per-clip variation / token norm | **23.0%** | **0.21%** |
| between-clip cosine (raw) | 0.944 | 1.0000 |
| between-clip cosine (centered) | −0.043 | −0.042 |
| within-clip token diversity (cos across the 128 tokens) | 0.993 | 1.0000 |
| ‖out(real) − out(zero-context)‖ | 70.6 (> token norm 55.4) | — |

Random init is input-sensitive; the trained connector is a constant emitter. Param
norms barely moved (proj_w 155→151; latents 12.5→12.25) — a small, targeted
reorganization whose sole effect was killing input-dependence. Mechanism: with
`gate ≈ 1e-3`, upstream gradients are tiny but *directionally consistent* ("reduce the
variance you inject"), and Adam rescales tiny-consistent gradients to full lr-sized
steps. 24k steps of that = a muted branch.

Two secondary architecture facts from the same probe:

- The 128 latent tokens are near-identical even at init (within-clip cos 0.993):
  128 queries × softmax over ~15k near-identical context tokens ≈ 128 copies of the
  context mean. Effective token budget ≈ 1, not 128 (attention-dilution; matches
  DETR/"uniform attention at init" literature, arXiv:2010.04159).
- The std-0.02 layer/region/stage embeddings are numerically invisible next to the
  projected content (‖proj‖ ≈ 125 vs ‖emb‖ ≈ 1.1) — the design intent ("depth &
  modality cues") never functioned.

### 1.3 Gates: random walk, never opened (confirms Tier-0)

`step-24000` gates: `mean|g| = 5.4e-4, max = 1.24e-3`, mixed signs across the 10
blocks — the signature of a parameter receiving only noise gradient.

### 1.4 Dose + gradient probes on the real pipeline

`scripts/analysis/pipe_probe.py` (real TI2V-5B, real clip + cache, A6000):

**DOSE (trained step-24000, real denoising forward, blocks 0–9):**

| Metric | Value | Meaning |
|---|---|---|
| ‖attn_vlm‖ (pre-gate) | 1848–2272 | vs ‖attn_text‖ 5.7–28.8 over the same queries |
| forced gate=1 ratio | **76–364×** | the branch is ~2 orders of magnitude off-scale — gate=1 init would explode; the calibrated "on" dose is ~0.005–0.01 (exactly SANA's 0.01 scale) |
| trained dose ratio (g·‖attn_vlm‖/‖attn_text‖) | 0.007–0.23 (mean ≈ 0.09) | the "inert" branch was actually injecting a **1–23% constant bias** into 10 blocks — a real distractor, plausibly part of the ID drop |
| attention entropy over the 128 VLM tokens | **4.852 = ln(128) exactly** | perfectly uniform — the DiT reads the 128 near-identical tokens as ONE averaged constant token |
| umT5 text-ctx token norm vs VLM token norm | ≈55 vs ≈35 | K-side magnitudes compatible; the mismatch is on the V/output side |

**GRAD (fresh init, DiT frozen, real training forward+backward, 2 seeds):**

| gate init | grad gate | grad k_vlm | grad v_vlm | grad proj_w | grad resampler |
|---|---|---|---|---|---|
| 0.0 | 0.102 | **0.0** | **0.0** | **0.0** | **0.0** |
| 0.1 | 0.108 | 0.0026 | 0.863 | 0.586 | 2.043 |
| 0.5 | 0.074 | 0.0020 | 1.469 | 0.998 | 3.465 |

The chicken-and-egg is exact, not approximate: at gate=0 every upstream parameter
receives literally zero gradient on the real pipeline. At 0.1 the bridge trains.
(k_vlm's grad stays small because attention over identical tokens is key-independent
— key gradients only appear once the tokens differentiate.) Per-step loss varied
0.037–0.059 across seeds at fixed weights — the flow-matching per-step variance that
produced the false-positive overfit "validation".

### 1.5 Norm-position probe: the existing RMSNorm is not the missing piece — centering is

The connector **does** normalize (`in_norm = RMSNorm(3072)`, applied after the
projection). `scripts/analysis/norm_position_probe.py` measured what the resampler
sees (pooled context, 24 clips / 8 tasks / random-init proj) under four variants:

| Variant | between-clip cos | 1-NN task acc (chance 12.5%) |
|---|---|---|
| A. current (proj → RMSNorm-3072) | **0.959** | 0.708 |
| B. RMSNorm-4096 → proj (SANA position) | **0.959** | 0.708 |
| C. per-dim mean-center → proj | **−0.028** | 0.750 |
| D. center → RMSNorm-4096 → proj | 0.342 | 0.708 |

Three lessons. (1) RMSNorm — *wherever placed* — leaves the constant direction
fully intact (A ≡ B at cos 0.959): it is a per-token **scale** fix (SANA's NaN
problem), not a geometry fix. (2) The single operation that kills the shared
direction is **dataset-level per-dim mean-centering** (C: cos −0.03). (3) The task
signal survives every variant in a probe sense (kNN 0.67–0.75) — the constant
doesn't erase information, it hijacks **attention**: softmax logits over
near-parallel keys are near-equal → the uniform attention (entropy = ln 128) and
mean-pool behavior we measured. Centering is what gives the resampler's queries
contrast to attend selectively. (Note D: naive per-token re-norm *after* centering
partially re-introduces correlation via residual spike-dim variance — order
matters; keep centering on raw features, keep RMSNorm for scale with its learnable
per-dim γ on the 4096 axis.)

### 1.6 The June-24 "validation" was a false positive

The overfit smoke ("loss first5 0.0347 → last5 0.0058, 83% drop") ran with the DiT
frozen and gate≈0 — at that operating point *almost nothing trainable had gradient*.
Flow-matching loss at batch 1 varies enormously with the sampled timestep/noise; the
"drop" was sampling variance, not learning. The |gate| movement (1e-4→2e-3 over 100
steps) was the same Adam random walk seen at 24k steps. **Lesson: an overfit gate for
this experiment must compare against a no-VLM control and pin timesteps.**

### 1.7 What the −3.4% actually was

- The eval loader (`load_conditioned`) is correct (rebuilds patched structure, fuses
  LoRA via `pipe.load_lora`, hard-fails on missing branch keys) → the score measured
  the real trained model.
- With the VLM path inert, the model ≈ baseline DiT + a *different* LoRA adapter
  (trained jointly with 600M dead params, different data order/seed) + a constant
  ~0.1% bias in 10 blocks. The ID-concentrated drop is consistent with a slightly
  worse adapter, and says nothing about conditioning.

---

## 2. Literature: why this failure was predictable, and what works

Four sweeps (gating dynamics; LLM-features-as-conditioning; redundant-conditioning;
learned-query collapse). Key convergent findings, with the strongest sources:

**(a) Scalar zero-init gates only open when the branch is load-bearing.**
Flamingo's tanh gates (arXiv:2204.14198, App. C.4) grow quickly — but its LM literally
cannot predict interleaved text without the image. ControlNet's zero-*conv* is
different in kind: per-weight gradients `∂L/∂W = δ·xᵀ ≠ 0` at `W=0` (and upstream is a
pretrained encoder copy). ELLA found AdaLN **beats** AdaLN-Zero for connectors.
ControlNeXt (arXiv:2408.06070) explicitly moved away from zero-init accumulation
("prolonged warm-up"). LayerScale/CaiT (arXiv:2103.17239): per-channel diagonal
scaling beats a scalar by >1pt and small-nonzero beats exact zero. **No published case
of our exact construction (scalar zero gate, frozen backbone, redundant signal)
succeeding.**

**(b) The proven pattern at exactly our junction is IP-Adapter** (arXiv:2308.06721):
`Z = Attn(Q,K,V) + Attn(Q,K',V')` — **no gate, weight fixed at 1**, K'/V'
**warm-started from the text K/V**, entire backbone frozen so the new branch is the
only trainable path. Identity-at-init, when needed, is achieved by **zero-initializing
an output projection per-weight** (Fixup/AdapterTune/ControlNet-style), which passes
thousands of gradient channels from step 1.

**(c) Redundant conditioning is ignored — by default.** Modality-laziness /
greedy-learner results (arXiv:2202.05306, 2305.01233); diffusion-specific: I2V models
shortcut through the clean condition image (arXiv:2406.15735). No positive precedent
of a duplicate-information stream helping without special training. The standard
fixes: **drop the redundant condition during training** — ControlNet replaces **50% of
text prompts with empty strings** for exactly this reason; InstructPix2Pix drops each
condition independently (5%/5%/5%) and uses two-scale CFG at inference.

**(d) LLM/VLM hidden states need a rescue recipe** (SANA, HunyuanVideo, LI-DiT,
UniFusion, Playground v3, ELLA, ThinkJEPA): RMSNorm **on the raw features before any
projection** + small nonzero learnable scale (SANA: 0.01 — NaN losses without);
mid-layer taps, never the raw final layer (intermediate beats final by up to 16%,
arXiv:2502.02013; UniFusion's learned weights rank penultimate layers lowest); a
**bidirectional refiner** over the causal features (LI-DiT's token refiner; UniFusion)
to fix measured positional bias; crop chat-template tokens (HunyuanVideo `crop_start`).

**(e) Learned-query poolers under-use input without competition or aux pressure.**
BLIP-2 needed stage-1 alignment losses; Q-Former queries end up "coupled, with
abundant overlapped information" (Slot-VLM); DETR-family fixes are positional/anchor
priors; Flamingo uses 64 latents × depth 6; IP-Adapter needs only 4–16 tokens.

**(f) Aux alignment losses inject information the denoising loss won't.**
REPA (arXiv:2410.06940): cosine alignment of DiT states (at ~30% depth, λ=0.5) to an
external encoder. **Caveat for us: VideoREPA (arXiv:2505.23656) shows naive REPA
degrades a pretrained video DiT** — use their Token Relation Distillation (L1 between
pairwise token-similarity matrices) instead; +24% physical-commonsense on
CogVideoX-5B finetuning.

**(g) ThinkJEPA never faced our problem — structurally.** Its V-JEPA predictor has
**no text prompt**: the VLM branch is the *only* semantic conditioning (replace, not
add), injected as FiLM modulation of every block (dense gradient from step 1). Its
ablation also warns: **either stream alone (encoding-only or AR-only) scored worse
than no VLM guidance** — directly relevant to our prefill-only ablation plan.

---

## 3. Answers to the three headline questions

**Was the RCA "gate didn't open" right?** Partially. The gate *is* the proximate
plumbing failure (upstream grads ∝ g = 0), but the deeper cause is redundancy: the
loss never wanted the branch, and what little gradient leaked through actively muted
the connector. Fixing only the gate would most likely reproduce the result with the
muting relocated into `k_vlm`/`v_vlm`.

**Is the VLM sending valid tokens?** Yes — 90–100% task-identifiable (kNN) from every
region of the cache, including the think trace. But the signal is ~0.2–2% of feature
magnitude, hidden under Qwen massive activations (top dim 200–550× median, constant
across clips) and anisotropy. Without per-dim centering/normalization *before*
projection, downstream modules see mostly a constant.

**Can WAN receive valid signals?** Yes, mechanically: the decoupled cross-attn
interface is the IP-Adapter topology, `q`/`o` shared with a trained text path,
magnitudes reconcilable via `norm_k_vlm`. What WAN lacked was (i) any gradient
pressure to read the tokens and (ii) tokens worth reading (constant emitter + 128
near-identical latents ⇒ effective conditioning ≈ 1 constant token). The dose probe
quantifies the interface's viability directly (§1.4).

---

## 4. The fix, grounded

### Architecture (v2 conditioning stack)

1. **Feature preprocessing — centering is the load-bearing op (probe-verified,
   §1.5):** subtract a per-layer per-dim **calibration mean** (computed once over
   ~1k cached clips, stored in the connector as a buffer) from the raw VLM states,
   THEN project. This is the only variant that removes the constant direction
   (cos 0.96 → −0.03) and restores attention contrast. Keep an RMSNorm with
   learnable per-dim γ on the raw 4096 axis for scale/spike-squashing
   (SANA's role for it) — but note RMSNorm alone changes nothing about the
   collapse geometry; don't re-norm per token after centering without care
   (probe variant D re-correlates).
2. **Kill the scalar zero gate.** Branch weight fixed at 1; identity-at-init via
   **zero-init of the branch value/output projection per-weight** (`v_vlm` zero, or a
   new `out_vlm` zero-Linear), giving dense gradient from step 1 (ControlNet/Fixup
   math). Warm-start `k_vlm` from the block's text `k` (IP-Adapter). **Calibrate the
   branch magnitude**: the dose probe measured attn_vlm 76–364× attn_text, so the
   branch output needs its own norm (RMSNorm on attn_vlm) or a per-channel LayerScale
   initialized ≈0.01 (SANA's value; NOT 1.0, NOT a zero scalar).
3. **Connector:** keep the Perceiver resampler but (a) drop latents to 32–64
   (Flamingo 64, IP-Adapter 16 — our 128-identical-tokens buys nothing), (b) add a
   2-block **bidirectional refiner** over the (normalized) VLM tokens before
   resampling (LI-DiT/UniFusion), (c) crop chat-template/`OTHER` tokens, (d) tap
   layers {4,…,32}, dropping 0 and 35 (intermediate-layer evidence).
4. **Trainable surface phase 1: bridge-only** (connector + branches; DiT/LoRA frozen)
   — the IP-Adapter/BLIP-2/ELLA condition under which the new path is the *only* way
   to reduce loss.

### Training (anti-redundancy)

5. **Text dropout 50%** during phase 1 (ControlNet's exact recipe), VLM-feature
   dropout 10% (enables null-plan CFG + utilization measurement), both 5%
   (InstructPix2Pix). On text-dropped samples the semantics can only route through
   the VLM branch.
6. **Phase 2:** unfreeze LoRA jointly, keep text dropout ~15%, branches warm.
7. **Optional but high-value: TRD aux loss** (VideoREPA form, λ=0.5, ~40% DiT depth):
   L1 between token-similarity structures of DiT states and VLM plan tokens — a
   gradient channel that exists even where denoising MSE is flat.
8. **Inference: two-scale CFG** (InstructPix2Pix equation) over text and plan;
   `‖v(c_T, plan) − v(c_T, ∅)‖` becomes the live train-time utilization metric.

### Instrumentation (never fly blind again)

9. Log per-block: gate/LayerScale magnitudes, ‖attn_vlm‖/‖attn_text‖, connector
   output per-clip deviation (the 23%→0.2% collapse would have been visible in the
   first 1k steps), and grad-norm ratio connector/LoRA.
10. Every N k steps: 20-clip mini-eval generating with plan vs null-plan
    (conditional-utilization, arXiv:2202.05306).

### Experiment roadmap — staged, one change per rung (owner decision 2026-07-09)

Owner rule: do NOT land the whole v2 stack at once — isolate each change so we
learn which ones matter. Approved for immediate implementation: **per-dim
mean-centering + zero-init W_out + k_vlm warm-start + 0.01 branch scale** (the
plumbing). Everything else advances one rung at a time, gated by short
instrumented probes so a dead branch costs ~2 GPU-hours to detect, not a full run.

**The 5k run is a TRIAGE GATE on branch liveness, not a mini final training run.**
Do NOT pick candidates by VBVR score at 5k. Pick by whether the VLM path becomes
LIVE, STABLE, and NON-COLLAPSED. If no candidate passes the winner rule, do NOT
launch full training — the branch is not live enough.

#### Fixed setup (owner, 2026-07-09)

Hold everything fixed and sweep ONE axis at a time. Fixed: existing VLM cache,
mean-centering ON, **bridge-only training (LoRA frozen)**, same seed, same clip
order, same fixed eval-probe set, same fixed timestep/noise probe batch. The
first 5k sweeps **text dropout only**.

#### The hard gates — IMPLEMENTED

`src/think_gen/instrumentation.py` (wired through `wan_patch`/`train_vlm_cond`/the
overfit harness) logs to `OUTPUT_PATH/conditioning_metrics.jsonl`;
`scripts/analysis/check_gates.py --profile {kill,triage}` prints a PASS/FAIL table
and exits 0 (GO) / 1 (NO-GO) / 2 (no metrics). Two profiles:

**`kill` — pre-5k E0 (200–500 steps): reject BROKEN plumbing only.**
Accept: connector grad > 0 AND branch grad > 0; dose ‖attn_vlm‖/‖attn_text‖ in
[1e-4, 0.5]; branch scale moving off init; no NaN; fixed-timestep loss below the
no-VLM control. Reject immediately: any connector/branch grad == 0; dose > 0.5;
connector output already collapsed (cos ~1.0). Catches broken plumbing in hours.

**`triage` — 5k winner rule: live, stable, non-collapsed, utilized.**

| Gate | Threshold | Dead-run value |
|---|---|---|
| connector_between_clip_cos | < 0.98 (& not stuck) | 1.0000 |
| within_clip_token_cos | < 0.995 | 1.0000 |
| dose ‖attn_vlm‖/‖attn_text‖ (scaled) | in [0.01, 0.2] | 5e-5 |
| plan_util ‖v(text,plan)−v(text,∅)‖/‖v‖ | > 1e-2, rising (after 2k) | ~1e-4 |
| **text_rescue** = loss(∅text,plan) − loss(∅text,∅plan) | **< 0** (after 2k) | ~0 / +ve |
| branch scale (max over blocks) | > 5e-3 (after 1k) | 1.24e-3 |
| connector grad norms | all groups > 0 | 0.0 |

`text_rescue < 0` is the DECISIVE gate: with the text dropped, does the plan
reduce the flow-matching loss? plan_util alone is necessary-not-sufficient (a
random branch also changes the output). Both come from the fixed-probe eval loop.
`branch_scale > 5e-3` NOT 1e-3: the dead run's random-walk gates peaked at
1.24e-3 and a 1e-3 gate would repeat the original Tier-0 mislabel.

#### Candidate design (sweep text dropout only)

Default (2 runs — directly answers "is dropout doing real work?"):
- **A:** bridge-only, text dropout **0%**
- **B:** bridge-only, text dropout **50%** (plan-drop 10%, both 5% in B only)

3-run variant if budget allows: A 0% / B 25% / C 50%. If 50% damages the normal
text-conditioned probe loss, fall back to 25%. Expected: 0% collapses again →
dropout necessary; 50% → plan_util rises + text_rescue goes negative → keep it.

#### Sequence

| Step | What | Cost | Gate |
|---|---|---|---|
| E0a arch | overfit harness (plain loop → EXACT grad norms), fixed-timestep, bridge-only | 1×A100, ~10 min | grad>0 (connector+branch); no NaN; dose sane; loss<control |
| E0b integ | short real `train_vlm_cond.py`, bridge-only, ~300–500 steps, **ZeRO-1** (grads readable) | 1–2×A100, ~30 min | `check_gates --profile kill` GO on the real DeepSpeed stack + params in ckpt |
| 5k triage | A/B (text-dropout sweep), bridge-only, ZeRO-2, probe eval every 250–500 | 2×(4×A100, ~2h) | `check_gates --profile triage` GO; pick by liveness |
| full | graduate the winning recipe (then joint-LoRA phase for the eval-vs-0.5704) | 4×A100, ~10h | VBVR mean_score |

E0 runs on A100, NOT A6000: it must exercise the real bf16 + accelerate +
DeepSpeed path (harness/real-loop divergence caused the June false-positive).
Grad-norm caveat: ZeRO-2 partitions gradients so `.grad` reads None on the main
rank → the grad>0 gate is authoritative only in E0a (plain loop) and E0b (ZeRO-1,
unpartitioned). At 5k (ZeRO-2) grad norms may be None; rely on
dose/collapse/utilization/text_rescue there.

**Do NOT sweep in the first 5k** (second wave, only after a live/utilized branch
exists): new tap sets, bidirectional refiner, TRD aux loss, replace-text variant.

The prefill-only checkpoint stays parked (old dead architecture; ThinkJEPA
ablation: single-stream guidance can score below no guidance).

---

## S1 Triage Results + `text_rescue` mechanism (2026-07-10/11)

The S1 A/B (text-dropout sweep) ran. Below is what the instrumented probes
showed, the decisive `text_rescue` finding, and the conclusion. **Headline: the
connector produces a genuinely useful plan at init, and the optimizer discards
it within ~500 steps — a "keep the good plan alive" problem, not a bad-plan
problem.**

### Setup as run

LoRA r32, 4×A100, Wan2.2-TI2V-5B, 209f/384², N=128, ZeRO-2, lr 1e-4, 1 epoch
(24,976 steps/epoch), metrics + `text_rescue` every 100 steps, `save_steps`
4000. Only axis: **text_dropout** — arm A (td0) = 0, arm B (td50) = 0.5.

### Infra fixes required to run it (each a distinct crash)

1. **RAM cliff** — the rank-0 calibration mean-fit materialized 1000 caches
   (~114 GB) in RAM, past the pod cap. → **streaming fit** (fold one cache at a
   time).
2. **PG-1 NCCL watchdog hang** — the rank-0-only fit (~40 min) stalled ranks
   1..N at the next collective past the default 10-min watchdog → SIGABRT. NOT
   the init-store timeout (that was a separate earlier fix). → **shard the calib
   across ranks + one all-reduce** (lockstep; also ~world_size faster). `--dist_
   timeout` still needed for init + all-reduce skew.
3. **Arm B training-start crash** — `_TextDropoutDataset` didn't expose
   `load_from_cache` (a bool DiffSynth's runner reads). Latent until arm B first
   cleared the fit. → `__getattr__` delegation (never pop the feature key —
   `parse_extra_inputs` indexes `data["vlm_feature"]`).
4. **Throughput** — dataloader-bound (ffmpeg decode of 209f/384² clips): 12 CPU
   → ~40% GPU util, 6.4 s/it (32 workers thrash on 12 cores). → 24 CPU → ~78%
   util, **1.75 s/it (~3.7×)**; only ~6 cores actually used. Memory over-
   provisioning (160 Gi from the pre-streaming fit) is now stale. VAE-latent
   caching (reuse the VLM cache; keep text live) is the throughput endgame.

### `text_rescue` — the decisive metric (was defined but never wired)

`text_rescue = loss(null_text, plan) − loss(null_text, null_plan)`; **negative =
the plan reduces loss when the text is dropped = it carries usable semantics.**
It logged `None` because nothing called it. Implemented as a **main-rank seeded
fixed-probe** on `ModelLogger.on_step_end`: every 100 steps, forward ONE fixed
sample twice with `prompt=""` — plan vs plan-nulled — under the SAME seeded
noise/timestep (`FlowMatchSFTLoss` draws both from torch's global RNG), so the
plan is the only difference. Safety (this is the class of change that caused the
watchdog hang): runs on `unwrap_model` (no DeepSpeed engine collectives; ZeRO-2
replicates params so a main-rank forward is safe, like the util counterfactual);
`_suspended` flag → no tick/dose/util pollution; `_null_plan` flag nulls the plan
without popping the key; RNG saved/restored so training noise is untouched;
wrapped in try/except so an aux-probe failure never crashes training.

### Results

**Arm A (td0, text_dropout=0)** — the clean, decisive run:

| metric | step 100 | ~step 5000 |
|---|---|---|
| **text_rescue** | **−0.0016** (plan cuts null-text loss ~29%) | **≈ 0** (noise ±1e-4) |
| branch_scale_max | 0.0100 (init) | 0.0056 (nearing 5e-3 dead-line) |
| between_clip_cos | ~0.98 | 0.983 (>0.98 → collapsing) |
| dose_ratio_mean | ~0.27 | 0.115 (fading) |
| utilization | — | 0.017 (output changes, but that's necessary-not-sufficient) |

`check_gates --profile triage`: **NO-GO** (connector_between_clip_cos fails;
`text_rescue<0` "passes" only on a noise-level negative — treat as ≈0). The
trajectory: text_rescue starts clearly negative and **decays to ~0 by step
~500**, tracking branch_scale's decline.

**Arm B (td50, text_dropout=0.5)** — ran to ~7k BEFORE `text_rescue` was wired,
so we have muting curves but not the decisive metric: branch_scale 0.01→0.0046,
utilization 0.031→0.008 (**muting persisted despite dropout**), dose settled
~0.20, grads flowing (grad-starvation from the June RCA is fixed). Stopped to
free resources + wire `text_rescue`; **not yet re-run with the probe.**

### Conclusion

- **Not a bad-plan problem.** text_rescue −0.0016 at step 100 proves the
  connector encodes real, loss-reducing semantics at init.
- **It's a keep-it-alive problem.** With the text always present during training
  the plan is redundant for the loss, so the optimizer suppresses the branch:
  scale mutes, connector collapses to a generic (non-clip-specific) output, dose
  fades, text_rescue → 0 within ~500 steps.
- **Plumbing + gated branch + LoRA alone does NOT sustain conditioning** (arm A
  confirmed; consistent with arm B's muting).

### Open + next

The one un-concluded question: does **arm B (text_dropout=0.5)** *keep*
text_rescue negative (dropout forces the plan to matter) or decay like arm A?
Arm B's earlier branch_scale muting is discouraging, but that was **without
text_rescue**, so the semantic verdict is unmeasured — needs arm B re-deployed
with the probe. If dropout alone is insufficient, the mechanism points the fix at
**preventing suppression of a useful signal**, not improving the plan: stronger/
scheduled text-dropout, a non-decaying or floored gate, or a plan-reconstruction
auxiliary loss that rewards the connector for staying informative.
