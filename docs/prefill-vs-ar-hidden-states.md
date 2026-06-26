# Prefill vs. autoregressively-generated hidden states: what each encodes

**Question (2026-06-26):** For VLM→WAN conditioning, what do **prefill** hidden states look like vs. hidden states after the model has generated the **whole (or partial) answer** autoregressively? How do they differ in the **amount** of information and the **kind** of information they encode?

Compiled from a 4-way literature sweep (CoT expressivity theory · interpretability/probing · latent-vs-explicit reasoning · prefill/decode mechanics + embedding inversion). Every claim is tagged **[proven]** (formal theorem), **[empirical]** (measured, with caveats), or **[contested]** (live disagreement). arXiv IDs inline. No claim is asserted beyond its evidence.

---

## 0. The two objects, mechanically

- **Prefill state.** One parallel forward pass over the whole prompt `[system + image + instruction]`. Produces a hidden state per token per layer; the keys/values are cached and **never recomputed** thereafter — in disaggregated serving they're literally shipped to another GPU read-only (vLLM 2309.06180; DistServe 2401.09670; Splitwise 2311.18677). **[fact]** Attention is **causal**: token *i*'s state sees only tokens ≤ *i*. **[fact]**
- **AR-generated state.** The hidden state of a *generated* token. Each one attends to the full prompt KV **plus all previously generated tokens**, so it reflects the input *plus the model's own unrolled computation so far*. The prefill states are unchanged underneath it. **[fact]**

The whole question reduces to: prefill states are a frozen encoding of the **input**; AR-generated states additionally carry the **running result of computation over that input**. Everything below quantifies that.

---

## 1. What a prefill state encodes — the INPUT, near-losslessly

Prefill states are an extremely rich encoding of *what the prompt says*:

- A single pooled embedding reconstructs 32-token text at **92% exact-match** (vec2text, 2310.06816). **[empirical; fragile out-of-domain/length — 2507.07700]**
- The prefill **KV cache** reconstructs inputs at **92–100% per-token** (Shadow-in-the-Cache, 2508.09442). **[empirical]**
- The **last-token** hidden state is **provably injective** (distinct inputs → distinct states, almost surely) with empirical 100% input recovery via a bespoke algorithm (2510.15511). **[proven, measure-theoretic + empirical; injectivity ≠ easy/robust recovery]**
- Even the thin final-position logit vector leaks **BLEU 59 / 27% exact prompts** (LM inversion, 2311.13647). **[empirical]**

**Crucial scope:** every one of these measures recovery of the **input tokens**. They show prefill states losslessly carry *"what the prompt says"* — they say **nothing** about whether the states carry *"what the prompt requires you to figure out."* That's §3.

### Position structure (causal)
Each prefill position is a **causal summary up to itself**; the **last token is the only position that has attended to the entire prompt** (SGPT 2202.08904; Echo 2402.15449; LLM2Vec 2404.05961). **[fact]** Early tokens are structurally blind to later context. Caveats: the last token is a **lossy, recency-biased, anisotropic** summary, and models under-use mid-context ("Lost in the Middle," 2307.03172) **[empirical]** — which is why embedding methods prefer weighted-mean / echo / bidirectional attention over naive last-token. A **trained** downstream consumer largely closes the causal-pooling gap (Echo's +6 MTEB zero-shot shrinks to ~+1 after fine-tuning, 2402.15449) **[empirical]** — relevant because our connector is trained.

### Depth structure (what layer encodes what)
Decoder-only representations move **surface/lexical (early) → syntactic → semantic (middle) → prediction/vocabulary-shaped (late)** (Tenney 1905.05950; Jawahar ACL P19-1356; for autoregressive LMs specifically Voita 1909.01380 via mutual information, Geva 2203.14680 / 2012.14913; logit lens 2020 / tuned lens 2303.08112). **[established]** Corollary: **intermediate layers are richer general-purpose features than the final layer** (Skean "Layer by Layer," 2502.02013, +up to 16% on MTEB; a mid-layer "compression valley" in autoregressive models). **[empirical]** Contested edge: final layers still matter for factual recall, and harder concepts resolve deeper — so "mid > final" is on-average and task-dependent, not universal (2404.07066, 2312.04333). **[contested]**

### Per-vector capacity
A hidden state is a **fixed-width vector of `d_model` floats, independent of prompt length** — a real fixed-size bottleneck. **[fact]** It stores **far more than `d_model` features** in linear superposition (Toy Models of Superposition, Anthropic 2022; Towards Monosemanticity decomposed 512 neurons → 4,000+ features, 2023; linear-representation hypothesis 2311.03658). **[empirical]** Honest correction: Johnson–Lindenstrauss gives an `exp(d)` ceiling of near-orthogonal *directions* (Engels 2405.14860), but realistic **usable** capacity under sparsity is **linear in `d` × 1/density, not exponential** (Toy Models appendix). **There is no rigorous "bits per hidden state" theorem** — quote any such number as a container size, not usable capacity.

---

## 2. What AR generation adds — COMPUTATION (serial depth), proven

A single prefill pass is one evaluation of a constant-depth, log-precision transformer, which lies in uniform **TC⁰** (Merrill–Sabharwal 2308.03212). **[proven]** Autoregressive generation iterates that bounded map, feeding each output back as input, so **the number of generated tokens is an effective serial-time parameter**:

- With `t(n)` decoding steps, expressivity climbs **TC⁰ → L (log steps) → exactly P (polynomial steps)** (Merrill–Sabharwal 2310.07923). **[proven containments; strict separations conditional on TC⁰≠NC¹, L≠P]**
- "Without CoT, serial computation is bounded by the (constant) depth; with T steps it is boosted to T" (Li et al. 2402.12875, simulates size-T circuits → P-complete). **[proven]**
- Constant-depth transformers **cannot** solve modular arithmetic / equation-solving / dynamic-programming **directly**, but **can** by generating the derivation (Feng et al. 2305.15408). **[proven, conditional]**
- Even a *linear* next-token predictor becomes Turing-universal under AR generation (Malach 2309.06979). **[proven, existence/construction]**

**Two caveats that are constantly misquoted:**
1. **Content-free tokens stay in TC⁰.** Filler ("…") tokens add *parallel* width but **not** the *serial* depth real reasoning gives — they cannot reach the inherently-serial problems (Pfau, Merrill, Bowman 2404.15758). **[proven + empirical]** Pause tokens help **only if the model was pretrained+finetuned to use them** (Goyal 2310.02226). **[empirical]**
2. **Raw input information is identical** prefill vs AR. AR adds **computed intermediate results** (deeper serial composition over the same inputs), **not new information about the frame**.

So the difference in "amount of information" is **not** more input-information (prefill already has it, §1) — it is the **result of strictly deeper serial computation** that a single bounded-depth pass provably cannot perform.

---

## 3. How much reasoning is *already latent* in prefill vs *needs* generation — two regimes (empirical)

This is the bridge between §1 (prefill = input) and §2 (AR = computation). The empirical picture is a **two-regime** split:

**Latent (prefill) suffices for:** perception, knowledge retrieval, single-hop inference, *bounded* search/planning, and "reasoning theater" (reformatting, decomposition).
- COCONUT *beats* explicit CoT on search/planning (ProsQA **97.0 vs 77.5**) by keeping a superposition of paths in continuous state (2412.06769). **[empirical]**
- Question-only linear probes predict answer correctness **before any generation** — but **fail on math** (2509.10625). **[empirical]**
- System-2 reformatting/decomposition distills cleanly into one pass (Rephrase-and-Respond 30%→98%; 2407.06023). **[empirical]**

**Generation is necessary for:** open-ended, many-step **serial** computation.
- GSM8K CoT collapses **52.8% → 7.1%** when distilled into a single pass (2407.06023). **[empirical]**
- Internalizing CoT into hidden states **plateaus and fails past ~9×9 → 11×11 multiplication** (2405.14838); implicit-CoT recovers only ~half of GSM8K (22% vs 44%, 2311.01460). **[empirical]**
- Latent **two-hop** reasoning does hop 1 reliably (>80%) but **degrades on hop 2 and doesn't scale** (2402.16837). **[empirical]**

**Live disagreement (flag honestly):** 2604.23351 (patching CoT hidden states recovers correct answers, even when the CoT text was wrong → answer is latent) and 2509.10625 say the answer is substantially *pre-present*; **2412.01113** shows via causal intervention that for multi-step arithmetic the answer is *barely detectable before CoT and computed on-the-fly during generation*. **[contested]** How much is latent is genuinely task/model-dependent — with math/long-serial-depth the consistent latent loser.

**Bandwidth framing (theoretical, not a hard law):** a survey estimates ~**15 bits per generated token** vs ~**41,000 bits in one 2560-dim FP16 hidden state** — a ~2,700× per-unit capacity gap favoring hidden states (2507.06203). This says the *channel* of a hidden state is wide; it does **not** say the depth-bounded pass *fills* it with the reasoning result.

**Added depth without tokens also works (if trainable):** recurrent-depth unrolling reaches reasoning a 3.5B model otherwise can't, no extra tokens (Geiping 2502.05171). **[empirical]** — but it requires an architecture/training change.

---

## 4. Direct answer

**What a prefill state "looks like":** a fixed, causal, near-lossless encoding of the **observation + task** — recoverable to ~92%+ as the input itself. Mid-layers carry the richest semantic features; the final layer is prediction/vocabulary-shaped; the last token is the most complete (but lossy, recency-biased) whole-prompt summary. It encodes *what is in the frame and what is being asked*, plus whatever inference fits in one constant-depth (TC⁰) pass.

**What a partial-AR state "looks like":** prefill states unchanged underneath; the generated-token states encode the input **plus the reasoning worked out so far**. The conclusion is **not yet** fully present — for serial tasks it is computed *on the fly* as tokens proceed (2412.01113), so at step *k* you have a *partial* plan, accumulating toward the end.

**What a whole-AR state "looks like":** the tail tokens carry the **completed, serially-computed result** (ordered plan / final configuration), reachable up to complexity class **P** with polynomial steps. The conclusion concentrates in the **late** generated positions — consistent with our own finding that the answer lives in the tail.

**Difference in AMOUNT of information:** per-vector capacity is identical (both are `d_model` floats). Prefill already encodes the **input** near-losslessly, so AR adds *no* input-information. What AR adds is **computed results** — the output of serial composition whose depth scales with token count (TC⁰ → P). For tasks within a bounded-depth pass, prefill already "has" the answer latently; for open-ended serial multi-step tasks, only generation materializes it.

**Difference in KIND of information:**
| | Prefill states | AR-generated states |
|---|---|---|
| Encodes | the **input**: scene, objects, task semantics; retrieval; single-hop & bounded-search inference | **derived results**: ordered plans, serial reasoning, arithmetic/DP/path-search outcomes |
| "Answers" | *what is here / what is asked* | *what follows / what to do* |
| Computation class | one pass ≈ **TC⁰** | up to **P** (∝ #tokens) |
| Richest tap | **mid/upper-middle layers** | mid layers + the **late (tail) tokens** where the conclusion accumulates |

---

## 5. Implication for think-gen (the frozen-VLM corollary)

Two facts combine into the decision-relevant point:
1. Our VBVR hard families (grid pathfinding, physics sims, multi-step transforms) are exactly the **open-ended serial-multi-step regime** where prefill is depth-limited and generation adds real, *proven* signal (§2, §3).
2. **Every latent-reasoning success required *training* the model to internalize reasoning** — COCONUT's curriculum, implicit-CoT distillation, pause/recurrent-depth all need training to use the latent depth (2412.06769, 2405.14838, 2310.02226, 2502.05171). **Our VLM is frozen.** So we *cannot* internalize the plan into the prefill states; for hard tasks the worked-out plan **only exists in the generated tokens.**

Therefore: **prefill gives us the scene/task understanding for free and near-losslessly** (great for the perceptual half of conditioning), but **the multi-step plan for hard tasks materializes only via generation** — which is why a *bounded* amount of generation (hard-capped reasoning, tail-pooled) is the principled middle path, not pure-prefill and not open-ended CoT. Caveats to respect: (a) the capacity of AR states is only realized if the chain is *load-bearing*, not filler/post-hoc rationalization (faithfulness caveat, 2305.04388 / 2307.13702 — about text, partly orthogonal to hidden-state use, but a caution); (b) how much is already latent vs computed-during-generation is task-dependent and contested, so this should be settled **empirically** (prefill-only vs prefill+capped-think A/B), not by theory alone.

---

## 6. References (arXiv · status)

**Mechanics:** vLLM/PagedAttention 2309.06180 · DistServe 2401.09670 · Splitwise 2311.18677
**Input recovery from states:** vec2text 2310.06816 · vec2text reproduction 2507.07700 · LM inversion 2311.13647 · injectivity 2510.15511 · KV inversion 2508.09442
**Position structure:** SGPT 2202.08904 · Echo 2402.15449 · LLM2Vec 2404.05961 · PromptEOL 2307.16645 · GRIT 2402.09906 · Lost-in-the-Middle 2307.03172 · Causal2Vec 2507.23386
**Depth structure:** logit lens (nostalgebraist 2020, blog) · tuned lens 2303.08112 · Layer-by-Layer 2502.02013 · Tenney 1905.05950 · Jawahar ACL P19-1356 (no arXiv) · Voita 1909.01380 · Geva 2203.14680 / 2012.14913 · Concept Depth 2404.07066 · LLaMA probing 2312.04333
**Capacity:** Toy Models of Superposition (Anthropic 2022) · Towards Monosemanticity (Anthropic 2023) · linear representations 2311.03658 · multi-dim features 2405.14860 · A Mathematical Framework for Transformer Circuits (Anthropic 2021)
**Expressivity (proven):** log-precision = TC⁰ 2308.03212 · CoT expressivity 2310.07923 · serial problems 2402.12875 · CoT mystery 2305.15408 · universal AR learners 2309.06979 · pause tokens 2310.02226 · filler tokens 2404.15758
**Latent vs explicit (empirical/contested):** COCONUT 2412.06769 · implicit-CoT-KD 2311.01460 · internalize-step-by-step 2405.14838 · latent multi-hop 2402.16837 · distill System-2 2407.06023 · latent-reasoning surveys 2507.06203 / 2505.16782 · answer-pre-present 2509.10625 / 2604.23351 · computed-during-generation 2412.01113 · recurrent depth 2502.05171
**Faithfulness (caution):** Turpin 2305.04388 · Lanham 2307.13702
