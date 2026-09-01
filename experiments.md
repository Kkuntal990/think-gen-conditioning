# Experiments

Run log for the VLM→WAN conditioning line of work. One entry per run, newest first.

> Split out of `think-gen` on 2026-09-01 (this repo's `main` is the former
> `experiment/vlm-wan-conditioning` branch). Entries up to 2026-06-20 are the shared
> Wan2.2-TI2V-5B baseline and also appear in `vbvr-realignment/experiments.md`; ⚠ entries
> dated before 2026-08-03 carry pre-re-score numbers (see the 2026-08-03 re-score entry).

Each entry records (per `CLAUDE.md` conventions): final metrics, what worked /
what failed + root cause, and artifacts (output dir on the PVC, wandb run, k8s
YAML, commit). Keep it concise; note only config diffs from the prior run.

---

<!-- Template
## YYYY-MM-DD — <run name>

- **Goal:**
- **Config:** model, framework, key flags (diffs from prior run only)
- **Artifacts:** `/outputs/checkpoints/<run>/`, wandb `<url>`, `k8s/<job>.yaml`, commit `<sha>`
- **Metrics:**
- **Result:** worked / failed + root cause
-->

## 2026-08-25 — Perception-arm SMOKE: all gates pass, after three defects that would each have cost a run

- **Goal.** Validate the perception extraction end to end on 200 clips before committing ~520
  GPU-hours of 32B extraction across 100k. Gates: plan leakage, umT5 token budget, section
  parseability, truncated-trace rate, family coverage.
- **Config (diffs from the plan arm).** `--prompt-variant perception`, `THINKING_BUDGET 1024`
  (down from 2048 — describing a frame needs far less than predicting one), `BATCH_SIZE 16`,
  resources trimmed 12cpu/64Gi → 6cpu/24Gi (GPU-bound step; the old ask only cost scheduling).
  Sampling is `rows[0::500]` via `NUM_SHARDS=500 LIMIT=0`, not `--limit 200`.
- **Artifacts.** `/outputs/vbvr/plan_text/perception32b_SMOKE_strat/` (200 rows + manifest),
  reports `/outputs/analysis/gates/smoke_strat/`, `k8s/job-perception-text-smoke.yaml`,
  commit `e31d4d5`.
- **Metrics (all 100 families, 2 clips each).**

  | gate | result |
  | --- | --- |
  | coverage | 200 rows, 100 families, 0 empty, 0 unclosed | 
  | plan leakage | 0/200 flagged |
  | composed umT5 budget (exact tokenizer) | p50 213, p90 337, **max 476 / 512**, 0 overflow |
  | sections lost | none |

- **RESULT — PASS, but only after three fixes, none of which announced itself as a failure.**

  1. **The metadata builder inverted the training signal.** `build_plan_metadata.py` parses the
     PLAN schema (`FINAL FRAME / KEY STEPS / SUMMARY`). Perception text has none of those, so
     `section(answer, "summary")` returned nothing, the code fell through to the caption
     fallback — which for this variant is the entire answer — and wrapped it in a `SUMMARY_LEAD`.
     All seven of those assert the END state. The composed prompt read *"…Move the object up
     off-screen, then return to the center. **The clip finishes with** SCENE: a plain light gray
     background…"* — telling Wan the clip ends in the state it starts in, on **100% of augmented
     rows across all 100 families**. It would plausibly have scored below plain LoRA and been
     written up as "perception does not help". Fixed with a perception recipe (`PERCEPTION_LEADS`)
     plus manifest-based variant detection that **fails rather than guesses** (`e474138`).
  2. **The smoke was reading one family.** `--limit N` takes the FIRST N rows and `metadata.csv`
     is family-contiguous (~1000 rows/generator), so every gate was validated against G-11 alone.
     Its composed max read 131 tokens and looked entirely safe; stratified across real families
     it is 3.4× that. Fixed with the stride, no code change (`ef7866e`).
  3. **The character cap does not bound the token budget.** `CHARS_PER_TOKEN = 3.3` assumes ≥3.3
     chars/token; measured on real composed prompts the densest families are **G-163 at 2.88** and
     **G-27 at 2.98**. At 2.88 a prompt sitting on the 1584-char cap is **550 tokens** — 38 over,
     and umT5 truncates **silently**. The smoke passed with 0 overflow *only because the dense
     families happen to be short*: the longest composed row was **1581 chars against a 1584 cap**,
     and G-27 came within 69 tokens of the budget on 2 samples, against 1000 clips per family in
     the real run. Lowering `CHARS_PER_TOKEN` globally was **rejected** — it over-trims the
     sparse-but-long families and discards symbol-table content, which is the point of the arm.
     The cap is now EXACT when a tokenizer is given; `--tokenizer` is **required** for perception
     and `fit_to_token_budget()` drops a whole trailing SECTION before cutting inside one
     (`e31d4d5`).

- **A gate passing is not the same as a gate being sound.** Defect 3 was found *after* the budget
  gate reported PASS, by asking what the safety margin actually was rather than accepting the
  verdict. Two of the three were invisible to every check that existed at the time.
- **Tooling added.** `scripts/analysis/perception_leak_check.py` (5 categories, per-family
  localisation; its first 5 real flags were all false positives — spatial "at the end of the
  x-axis" and "adjacent to the next" — and were excluded with regression tests) and
  `scripts/analysis/run_perception_gates.sh` (the whole chain). Tests 349 → 381.
- **NOT LAUNCHED.** The 100k extraction is an owner decision: ~520 GPU-hours, 65h wall on 8 A100,
  competing for the same scarce A100s as the seed-noise arms. It should wait on that measurement,
  which may show the bench cannot resolve a BindWeave-sized +0.0245 at n=500 at all.

---

## 2026-08-13 — Run A SCORED: conditioning is HEALTHY and the score is WORSE. Reasoning-hidden-state injection is a dead end.

- **Goal.** Score the Run A checkpoint (32B hidden-state conditioning, the first run whose connector
  did NOT collapse — see the 2026-08-11 entry) on VBVR-Bench with exact train/eval feature parity.
- **Metrics (VBVR-EvalKit, 500 clips, `cv2 4.11.0` / `numpy 1.26.4` = post-repair regime, 0 error clips).**

  | arm | planner | conditioning | ID | OOD | Overall | vs Run A |
  | --- | --- | --- | --- | --- | --- | --- |
  | **Run A** | 32B | **hidden states + connector** | 0.6074 | 0.4625 | **0.5350** | — |
  | plain LoRA | none | none | 0.6631 | 0.5101 | 0.5866 | **+0.0516** |
  | Run B | 32B | plan TEXT, in training | 0.6760 | 0.5410 | 0.6085 | **+0.0735** |
  | blind-32B | 32B | plan TEXT, eval only | 0.6638 | 0.5786 | 0.6212 | **+0.0862** |

- **RESULT — DECISIVE NEGATIVE, and the most informative one yet.** Run A is **below every valid
  comparator**, by margins outside the ~±0.039 family-clustered noise band, and **below doing
  nothing at all** (plain LoRA, −0.0516). Damage is spread across both splits (ID −0.0557,
  OOD −0.0476), unlike the earlier OOD-only patterns.
- **WHY THIS ONE SETTLES IT.** Every prior conditioned run was confounded by connector collapse
  (`between_clip_cos → ~0.99`), so a bad score could always be blamed on plumbing. Run A is the
  first with the mechanism demonstrably WORKING — `between_clip_cos` 0.071, `effrank` 4.68 → 7.65,
  all 10 injected blocks carrying live dose, on the strongest planner we have — and the score got
  WORSE. Conditioning health and conditioning utility are now **decoupled**: fixing collapse does
  not help, so collapse was never the binding constraint.
  This corroborates two independent prior findings instead of contradicting them: the decodability
  probe's **NO_SIGNAL** verdict (no decodable structure beyond first-frame+prompt) and the
  incremental probe's mere **+0.0133** for hidden-over-text. A live, clip-specific but
  UNINFORMATIVE signal is net harmful — same conclusion the s_P sweep reached.
- **VERDICT: reasoning-hidden-state injection is a dead end.** The lever is the SIGNAL, not the
  injection, the gate, the dropout table, or the planner scale. Text conditioning is strictly
  better than hidden-state conditioning here (0.6085/0.6212 vs 0.5350), and eval-time text
  injection with NO retraining (0.6212) beats everything we have trained.
- **NOT COMPARABLE, do not cite as a Run A win:** A1/RO at 0.4997–0.5138 and the s_P sweep were
  scored on unpinned `cv2` before the 2026-08-03 repair and were never re-scored. "Run A beats the
  8B conditioned arms by +0.02" is NOT supported.
- **PARITY — verified, not assumed** (this is what made the number trustworthy):
  bench features built by the SAME manifests as Run A's training features (sed copy, only
  name/labels + 3 data paths changed; model/`endstate`/`multi_with_final` 8 taps/two-stage/
  thinking-budget 2048 byte-identical). 500/500 gen records, `answer_closed` **100%**;
  500/500 caches, integrity CLEAN (verified twice), 68.9 GB; per-cache 172 MB ≈ 8×2100×5120×2 bytes
  which independently confirms **5120-dim** features, not 4096-dim 8B; `cache_path_for` — the
  eval's own helper — resolves for all 500 rows; ckpt `feature_mean` non-zero and identical to the
  training banner. Eval ran in cache mode (`--vlm-cache-root`, "no VLM loaded"), so the launcher's
  8B default was inert, and the free-gen-vs-budgeted-thinking mismatch was bypassed entirely.
- **BUG FIXED — 3rd unpinned-dependency failure.** `k8s/job-vbvr-eval-gen-vlmcond.yaml` cloned
  DiffSynth WITHOUT pinning, so it took upstream HEAD (2.1.1) whose `wan_video.py` imports
  `torch.nn.attention.flex_attention` (absent in torch 2.4.0) → shard 0 died at `build_pipeline()`.
  Now pinned to `a205acb` like the training manifests. This is a CORRECTNESS issue too, not just
  importability: `verify_cfg_seam()` exact-anchor-checks DiffSynth's CFG structure, so a drifted
  version either aborts or silently changes guidance. **Still unpinned elsewhere:**
  `job-e0a-overfit`, `job-vbvr-eval`, `job-wan-1p3b-smoke`, `jupyter-dev`, `pod-vlm-overfit`.
- **Infra:** 1 gen shard lost to a dead node (kubelet `:10250` i/o timeout); absorbed cleanly since
  the eval skips clips whose `.mp4` exists (`if out_mp4.exists(): continue`) and `backoffLimit=24`.
  Bench extraction resources right-sized 12 cpu/112 Gi → 4 cpu/32 Gi after measuring 125m cpu /
  5.7 Gi actual (the 62 GiB of weights sit on the GPU; vLLM mmaps the ckpt from cephfs).
- **Artifacts:** `/outputs/eval/vlmcond-q32ba-s24990.results.log`, 500 mp4 under
  `/outputs/eval/vlmcond-q32ba-s24990/`, features
  `/outputs/vbvr-bench/vlm_cache/qwen3vl32b-endstate/`, `k8s/job-bench32b-{gen,encode}.yaml`,
  ckpt `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-lora-q32ba/step-24990.safetensors`.

## 2026-08-11 — Run A (connector on 32B features): FIRST conditioned run that does NOT collapse

- **Goal.** Train the VLM→WAN connector on **Qwen3-VL-32B** hidden states (d_vlm 5120, 8 taps of
  64 layers), one variable vs the 8B arms A1/RO which scored 0.4997–0.5138 (below plain LoRA).
  Every prior conditioned run — LoRA, full-FT, A1, RO — ended with the connector **collapsed**
  (`between_clip_cos → ~0.99`, i.e. conditioning identical for every clip).
- **Config.** `launch_vlm_cond.sh --mode full --train-mode lora --gpus 4 --gpu-type a100
  --cache-root …/qwen3vl32b-endstate-100k --name-suffix q32ba --save-steps 5000`; lr 1e-4,
  1 epoch = 24,990 steps, N=128 latents, inject blocks 0–9, trainable 813.3M, ZeRO-2,
  resume=bitexact. Anti-collapse stack **unchanged** from A1/RO so this is one variable:
  `--anchor --anchor_disp_normalize --fixed_scale 0.01 --cond_dropout --cond_dropout_table default`.
- **Metrics (`[cond-metrics]`, global step).**

  | step | between_clip_cos | effrank | dose_mean | util |
  | --- | --- | --- | --- | --- |
  | 100 | 1.0 (init) | — | — | — |
  | 1000 | 0.3831 | 4.68 | 0.141 | 0.0130 |
  | 5000 (gate) | 0.0257 | 5.75 | 0.264 | 0.0156 |
  | 13000 | 0.0572 | 7.30 | 0.476 | — |
  | 21000 | 0.0059 | 6.16 | 0.464 | — |
  | 24900 (final) | **0.0714** | **7.65** | 0.303–0.778 | 0.0264 |

  Final also: `connector_token_norm` 69.99, anchor align −0.988 / disp −2.0 / vicreg 0.002,
  **all 10 injected blocks carry nonzero dose** (0.14–1.33), `branch_scale` 0.01001 throughout.
- **RESULT — the collapse is fixed.** `between_clip_cos` moved AWAY from 1.0 monotonically
  (1.0 → 0.38 → 0.026) and `effrank` rose 4.68 → 7.65: the conditioning became *more*
  clip-discriminative and higher-dimensional as training progressed. This is a property of the
  **connector output**, not of the gate, so it is not an artifact of freezing the LayerScale.
  Note post-resume readings warm up (1.0 → 0.33 → 0.05 over ~2k steps), so only settled values
  are comparable across restarts.
- **CORRECTION.** `--fixed_scale 0.01` **FREEZES** the per-channel LayerScale and removes it from
  training (`train_vlm_cond.py:591` `br.scale.fill_()`, `:594` "FROZEN … not trained"). So
  `scale_max = 0.01001` is that constant and is **NOT** evidence the branch wants more influence;
  "raise fixed_scale next" is unsupported by this run. `dose_mean` rising 0.14 → ~0.6 with the
  scale frozen IS meaningful — it is the connector's own output magnitude growing.
- **CAVEAT — healthy metrics ≠ better VBVR.** A1/RO had live conditioning and still scored below
  plain LoRA; the decodability probe found no signal beyond first-frame+prompt, and hidden adds
  only +0.0133 over text. The eval decides. Compare ONLY against provenance-matched arms
  (plain LoRA 0.5866, blind-32B eval-only 0.6212, Run B 0.6085) — see the 2026-08-10 entry.
- **INFRA — 4 pod failures, all `UnexpectedAdmissionError` ("no healthy devices present; cannot
  allocate unhealthy devices nvidia.com/a100")**: 3 on `node-1-3`, 1 on `node-2-3`, finishing on
  `node-2-4`. So this is a **cluster-wide intermittent A100 device-health fault, not one bad node**
  — a host denylist (added to `job-wan-ti2v-5b-vlm-cond.yaml` for node-1-3) does not fix it.
  What contained the damage was **frequent checkpointing + bitexact resume**, validated ORGANICALLY
  5×: losses per failure fell 4,700 → 2,300 → ~1,000 steps as the committed floor climbed
  (5000 → 10000 → 20000). Each retry also re-stages 100k clips (~1 h) because `/localdata` is a
  per-pod emptyDir. NOTE `SAVE_STEPS` > the failure interval risks a **livelock**: attempts 1–2
  both died before the next commit and repeatedly resumed from the same step 5000.
- **Throughput** ~1.9–2.1 s/it (≈3.7× the 8B conditioned runs' ~7 s/it). Memory sawtooths to
  ~157 Gi then reclaims to ~98 Gi with restartCount 0 — that is **reclaimable page cache** from
  streaming clips off `/localdata`, NOT a leak, and not a pre-OOM signal.
- **Artifacts:** `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-lora-q32ba/step-24990.safetensors`
  (1.63 GB, 737 tensors = 57 connector + 680 LoRA/branch), `conditioning_metrics.jsonl`,
  `k8s/job-wan-ti2v-5b-vlm-cond.yaml`, wandb `sccn/think-get`.
- **BLOCKER for the eval:** no **32B** bench feature cache exists (all five under
  `/outputs/vbvr-bench/vlm_cache/` are `qwen3vl8b-*`). `launch_vbvr_eval_vlmcond.sh` defaults to
  8B/`planning`/free-gen thinking, which would feed **4096-dim** features to a **5120-dim**
  connector. Needs a 32B/`endstate` bench extraction, then eval via `--vlm-cache-dir` for exact
  train/eval parity (and no VLM loaded per shard).

## 2026-08-10 — PLAN-TRAINED DiT (Run B): training on plans does NOT beat injecting them at eval

- **Goal.** Remove the standing confound: every plan-vs-plain number so far was measured on a
  DiT that had **never seen a plan in training**, making them lower bounds. Run B is the first
  DiT trained with plans in the prompt, so it tests whether that confound was hiding a gain.
- **Config (one variable vs the plain LoRA r32 recipe).** Only `DATASET_METADATA_PATH` differs:
  `metadata_plan32b.csv` instead of `metadata.csv`. Everything else identical — Wan2.2-TI2V-5B,
  LoRA r32 on `q,k,v,o,ffn.0,ffn.2`, lr 1e-4, 1 epoch, `dataset_repeat 1`, `grad_accum 1`,
  per-GPU batch 1, 4×A100 ZeRO-2, 384×384/209, NVMe staging. 24,990 steps = one clean epoch
  over 99,958 clips, ~11 h.
  The plan text is **BLIND 32B** (first frame + task prompt only, `thinking_budget 2048`) — the
  same phase-1 generate pass that fed the hidden-state caches. Composition: `--mode augmented`
  (no quality tag; judge scores were unavailable, `score_missing: 99958`), SUMMARY-first with the
  FINAL FRAME section dropped and a hard char cap → p90 ≈ 315 umT5 tokens, only **2** of 99,958
  rows truncated (`text_len=512` truncates silently, so ordering matters). Regularizers
  `--plain-frac 0.10` (10,106 rows keep the untouched prompt) and `--steps-drop-frac 0.15`
  (10,451 rows omit KEY STEPS), which keep the model able to run plan-free for plan-CFG.
- **Metrics (VBVR-EvalKit, 500 clips, pinned `cv2 4.11.0` / `numpy 1.26.4` → post-repair regime).**

  | arm | planner | plan in training? | ID | OOD | Overall |
  | --- | --- | --- | --- | --- | --- |
  | plain LoRA | none | no | 0.6631 | 0.5101 | 0.5866 |
  | blind, eval only | 8B | no | 0.6206 | 0.5403 | 0.5805 |
  | blind, eval only | **32B** | no | 0.6638 | 0.5786 | **0.6212** |
  | **Run B** | **32B** | **yes** | **0.6760** | **0.5410** | **0.6085** |
  | oracle, eval only | 8B + true final frame | no | 0.7085 | 0.6325 | 0.6705 |

- **RESULT — NEGATIVE against the correct comparator.** The matched arm is **blind 32B at eval
  only (0.6212)**, not plain LoRA and not blind 8B. Run B is **-0.0127 below it**: training the
  DiT on plans did **not** beat simply feeding the same 32B plans to the un-retrained plain LoRA.
  Decomposed vs blind-32B: **ID +0.0122, OOD -0.0376** — plan-training traded OOD away for a
  little ID, netting slightly negative. Both deltas sit inside the ~±0.039 family-clustered
  noise band, so the honest verdict is **no improvement detected**, not a loss.
  Against plain LoRA, Run B is +0.0219 — but eval-time 32B injection already earns +0.0346 with
  **zero** retraining, so training captured *less* of the available gain.
- **METHODOLOGICAL TRAP (cost me a wrong conclusion first).** Arms differ in **planner scale**
  as well as in the variable under test. Comparing Run B against blind **8B** (0.5805) produced
  a false story — "plan-training repairs the in-domain damage" — when that damage is an **8B
  artifact**: blind-32B already has ID 0.6638 ≈ plain's 0.6631, so with a 32B planner there is
  no ID damage to repair. **Always annotate planner provenance per arm before differencing.**
  For the same reason the 0.6705 ceiling is **8B**-with-answer, so "% of headroom closed" is not
  computable for 32B plans — the 32B ceiling is still unmeasured and needs the 32B oracle arm
  (`k8s/job-oracle32b-bench-text.yaml`), as the redesign note already states.
- **Not yet done:** the paired family-clustered significance test. Per-clip JSONs are persisted
  for both arms, so it is runnable on CPU.
- **Artifacts:** `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-lora-plan32b/step-24990.safetensors`
  (161 MB), `/outputs/eval/plan32b-s24990/` (500 mp4) + `plan32b-s24990.results.log`,
  per-clip `/outputs/tools/VBVR-EvalKit/evaluation_results/plan32b-s24990/`,
  `k8s/job-wan-ti2v-5b-lora-plan32b.yaml`, `k8s/job-plan-metadata-100k.yaml`, wandb `sccn/think-get`.

## 2026-08-07 — A1 CONTROL: the 32B's headline gain is SCALE, but the two levers act on different splits

- **Goal.** A2 raised model size (8B→32B) and thinking budget (512→2048) together, so its
  +0.0407 was unattributed. A1 = **8B at budget 2048**, everything else byte-identical to A0
  (same ENDSTATE prompt, same frozen LoRA DiT `step-24990`, same 500 clips, seed 1).
  A1 - A0 = budget effect; A2 - A1 = scale effect.
- **Config.** `k8s/job-blind8b-bigbudget-bench-text.yaml`: 8B, `--tensor-parallel 1`,
  `THINKING_BUDGET=2048`, `MAX_NEW_TOKENS=6144`, `BATCH_SIZE=48`, 1xA100, 18 min,
  **500/500 written, 0 unclosed**. Eval 8 shards x A100.
- **Artifacts.** `/outputs/vbvr-bench/plan_text/endstate_blind8bbb/`,
  `prompt_map_blind8bbb.csv`, `/outputs/eval/blind8bbb-plan-arm/`, src `/outputs/blind8bbb-src`.

- **A1 is a GENEROUS control, not a weak one.** At the same budget the 8B thinks *more* than
  the 32B — mean think chars A0 2112 → **A1 7292** vs A2 5556. The bigger model reaches its
  answer faster. Answer length is flat across all three (931 / 881 / 915 chars), so what Wan
  receives is comparable in size; the manipulation is content, not length. All three arms
  closed 500/500 — A0's "98.1% hit the cap" truncated *reasoning*, never the answer.

- **Scores (VBVR-Bench `mean_score`, repaired EvalKit, same DiT):**

  | arm | Overall | In-Domain | OOD |
  | --- | --- | --- | --- |
  | A0 8B b512 | 0.5805 | 0.6206 | 0.5403 |
  | **A1 8B b2048** | **0.5759** | **0.6494** | **0.5025** |
  | A2 32B b2048 | 0.6212 | 0.6638 | 0.5786 |

- **Decomposition of A2 - A0 (paired, CR1 family-clustered, 100 families):**

  | effect | Overall | In-Domain | OOD |
  | --- | --- | --- | --- |
  | budget (A1-A0) | -0.0045 (t=-0.40) | +0.0288 (t=1.95) | **-0.0378 (t=-2.33)** |
  | scale (A2-A1) | **+0.0453 (t=3.38)** | +0.0144 (t=0.91) | **+0.0761 (t=3.65)** |
  | total (A2-A0) | +0.0407 (t=2.86) | +0.0432 (t=2.58) | +0.0383 (t=1.65) |

- **Result — three findings, the second of which complicates the A2 headline:**
  1. **Overall, budget buys nothing** (t=-0.40). The 32B gain is scale. Confound resolved.
  2. **But the levers hit different splits.** Budget moves In-Domain (+0.0288) and *hurts* OOD
     (-0.0378); scale moves OOD (+0.0761) and barely moves In-Domain (+0.0144). Since the
     shuffled control established OOD responds to *any* structured prose (oracle-shuffled OOD
     is only +0.0343, t=1.72 n.s.) and **A2 is not better than shuffled on OOD (-0.0196,
     t=-0.66)**, most of the 32B's headline gain is a prose-quality effect, not reasoning.
  3. **On the correctness axis (In-Domain vs shuffled) the ladder is monotone but slow:**
     A0 +0.0266 (t=0.87) → A1 +0.0554 (t=1.88) → A2 +0.0698 (t=2.67) → oracle +0.1145 (t=4.73).
     Notably **budget contributes more of this than scale does** (+0.0288 vs +0.0144), though
     neither increment is individually significant.
- **The sobering control: no blind planner significantly beats NO plan.** vs plain (0.5866):
  A0 -0.0061 (t=-0.31), A1 -0.0107 (t=-0.58), A2 +0.0346 (t=1.87, CI straddles zero). Scaling
  the planner 4x and quadrupling its thinking still leaves the whole family inside the noise
  band of feeding the DiT no plan at all.

## 2026-08-08 — 2x2 MODALITY DIAGNOSTIC: the hidden-vs-text verdict was a TARGET artifact (retraction confirmed)

- **Goal.** The 2026-08-05 entry concluded "hidden states carry ~5x less than the text -> no
  headroom -> do NOT build the connector". Owner objected that `D_hidden` vs `D_text` is not a
  fair race: both are scored against a **text** target, so the text source is same-modality
  (shared surface form with the oracle summary, much of it re-describing the FIRST frame) and
  already lives in the target's embedding space. Complete the 2x2 to settle it.
- **Method.** Same `features_v2.npz` (500 bench clips, 8B, 100 families), same pipeline, and
  **Phase 1's exact configuration** — `centering=raw`, `rank=64`, 1000 within-family
  permutations — read off the stored Phase-1 shard JSONs rather than assumed. Two new cells
  (`C` = hidden -> oracle HIDDEN, `E` = text -> oracle HIDDEN) plus their within-family
  derangement shams; the two `D_*` cells are the recorded Phase-1 values. Run locally on CPU
  (the cluster was refusing new jobs, see below).

- **THE 2x2 (s_hat, z):**

  | source | -> oracle HIDDEN | -> oracle SUMMARY |
  | --- | --- | --- |
  | blind **HIDDEN** | **+0.0295 (z +3.40)** | +0.0211 (z +2.35) |
  | blind **TEXT** | +0.0245 (z +2.88) | **+0.1074 (z +10.33)** |

  Shams all negative (-0.0116, -0.0012, -0.0069, -0.0181), so **all four effects are real**.

- **RESULT: the ratio flips with the target's modality.** hidden/text is **1.20** against the
  hidden target (hidden AHEAD) and **0.196** against the summary target (text 5.1x ahead) — a
  **~6x interaction** produced by nothing but which space the target lives in. "Hidden carries
  less than text" is therefore a property of the chosen target, not of the representations.
  **The 2026-08-05 verdict is retracted; the connector was not ruled out by that evidence.**
- **Asymmetry worth noting:** text's home advantage (5.1x) is much larger than hidden's (1.20x),
  so this is not a symmetric artifact — but it is more than enough to void a 5x claim.
- **Config sensitivity (why rank matters).** A first pass at `family_mean`/rank-8 made the
  hidden target look degenerate (`C` z=+0.21, and `E` fell BELOW its sham). Rank-8 cannot read a
  4096-d hidden target — `pls.py`'s own docstring records that rank-8 failed to detect even a
  known-perfect source — so the rank-64 numbers are the trustworthy ones, and they are also the
  configuration the original verdict was computed in. Keep both when reporting.
- **STILL OPEN — the decision-relevant test.** Neither column answers "does hidden add anything
  ON TOP OF text?". That is the incremental test (target from text alone vs text (+) hidden,
  increment against the same within-family null), which is immune to the modality asymmetry and
  is what a text+hidden conditioning design actually needs.

- **Infra/tooling found along the way:**
  - `numpy.linalg.svd` raised `SVD did not converge` at rank 64 on macOS (Accelerate) where the
    cluster's BLAS succeeded — an analysis reproducible only on its original machine. Added
    `planprobe.pls.svd_safe` (falls back to an eigendecomposition of the smaller Gram matrix),
    routed all three SVD sites through it, + a test that forces the fallback and checks it
    reconstructs A. 269 tests pass.
  - Nautilus admission webhook denies ALL new jobs while the account's requested-vs-used ratio
    is poor ("resources utilization is too low"). Caused by the 8 encode pods requesting cpu 7 /
    96Gi each (768Gi) against ~142Gi measured use. Running this analysis locally sidestepped it.

## 2026-08-06 — A2 SCALE ARM: a 32B planner recovers ~61% of the correctness-attributable gain

- **Goal.** Phase 1 showed the blind 8B planner is the bottleneck (its plan is worth -0.006 on
  VBVR while a correct plan is worth +0.09). Owner hypothesis: **a bigger VLM plans better**.
  Test it by swapping only the planner — Qwen3-VL-8B-Thinking → **Qwen3-VL-32B-Thinking** —
  with the same ENDSTATE prompt, the same frozen LoRA DiT, the same 500 bench clips.
- **Config (diffs from the blind-8B arm).** `MODEL_ID=Qwen/Qwen3-VL-32B-Thinking`,
  `--tensor-parallel 2` (66 GB of weights), 2xA100. **Also raised** `THINKING_BUDGET` 512 → 2048
  and `MAX_NEW_TOKENS` 3072 → 6144, `BATCH_SIZE` 48 → 16. Generation 60 min, 500/500 written,
  **0 unclosed** (the 8B arm at budget 512 hit the cap on 98.1% of clips). Thinking length
  2168 → 6030 chars. Eval: `launch_vbvr_eval.sh --shards 4 --gpu-type a100`, LoRA
  `wan22-ti2v5b-vbvr-100k-lora/step-24990`, prompt-map `prompt_map_blind32b.csv`.
- **Artifacts.** `k8s/job-blind32b-bench-text.yaml`, `/outputs/vbvr-bench/plan_text/endstate_blind32b/`,
  `/outputs/eval/blind32b-plan-arm/`, src `/outputs/blind32b-src`.

- **Metrics — VBVR-Bench `mean_score`, all arms on the repaired EvalKit, same DiT:**

  | arm | Overall | In-Domain | OOD |
  | --- | --- | --- | --- |
  | oracle (frame 1 + TRUE final frame) | 0.6705 | 0.7085 | 0.6325 |
  | **blind 32B** | **0.6212** | **0.6638** | **0.5786** |
  | shuffled (a sibling's correct plan) | 0.5961 | 0.5940 | 0.5982 |
  | plain (no plan) | 0.5866 | 0.6631 | 0.5101 |
  | blind 8B | 0.5805 | 0.6206 | 0.5403 |

  Paired, family-clustered (CR1, 100 families):
  - **32B - 8B = +0.0407, t=2.86** — scale helps, significantly.
  - **32B - shuffled, In-Domain = +0.0698, t=2.67** — ~61% of the correctness-attributable
    effect (oracle - shuffled ID = +0.1145). This is the number that matters: it is measured
    against a control that already supplies generic well-formed prose.
  - **oracle - 32B = +0.0493, t=3.09** — a large gap to the ceiling remains.
  - **32B - plain = +0.0346, t=1.87** — CI straddles zero. Against the *no-plan* baseline the
    32B arm is not yet significant.

- **Result: the owner's scale hypothesis is confirmed in direction and partly in size**, with one
  unresolved confound — **thinking budget was raised at the same time as model size**. The 512 cap
  bound 98.1% of 8B clips, so an unknown share of +0.0407 may be "allowed to think", not
  "more parameters". Arm **A1 (8B at budget 2048)** was launched to attribute it:
  A1 - 8B = budget effect, 32B - A1 = scale effect.
  **RESOLVED 2026-08-07 (see the A1 entry above):** overall the gain is scale (budget t=-0.40),
  but the split decomposition shows scale acts mainly on OOD — the split that responds to any
  well-formed prose — so the "61% of the correctness-attributable gain" framing above should be
  read alongside the fact that A2 does not beat the shuffled control on OOD at all.

## 2026-08-05 — PHASE-1 HIDDEN-STATE PROBE: hidden states carry LESS than the text; conditioning has no headroom

> **⚠ VERDICT RETRACTED 2026-08-08 (owner objection, correct).** The hidden-vs-text
> comparison below is **not fair**, so the "no headroom / do NOT build the connector"
> conclusion is NOT supported by it. `D_text` is a **same-modality** test (text source →
> text target) and gains two advantages unrelated to future information:
> (a) **surface-form overlap** — blind text and the oracle summary are written by the same
> model from the same template, and much of the shared wording is the model
> re-describing the **first** frame, not the future; (b) **home-space advantage** — the
> target *is* a text embedding, which the text source already inhabits while the hidden
> states must be linearly mapped into it.
> The within-family sham removes family-level template/style but NOT clip-specific
> first-frame verbalization, and the FWL block residualizes on a DINOv2 *image*
> embedding, which cannot catch "the model literally wrote the words *six blue shapes*".
> What the numbers license is only: *under a rank-8 linear map into text-embedding space,
> hidden recovers less than text does.* That is a much weaker claim.
>
> **Redesign (specified, not yet run — needs a 32B ORACLE arm as the target):**
> 1. **2x2 modality diagnostic**: sources {hidden, text} x targets {oracle hidden, oracle
>    summary}. If each source wins on its OWN-modality target, the effect is home-field
>    advantage and this comparison is void.
> 2. **Incremental test** (the decision-relevant one): fit the target from text alone,
>    then from text ⊕ hidden, and test the increment against the same permutation null.
>    Text becomes the BASELINE rather than the competitor, so the asymmetry stops
>    mattering — and it directly answers "does hidden add anything text does not?",
>    which is what a text+hidden conditioning design actually needs to know.

- **Goal (no Wan involved).** Blind plan text moves VBVR by -0.006 while a correct plan moves
  it +0.09. Does the one-frame VLM nonetheless *encode* future-state information internally
  that its writing discards? If yes, bypass the text and wire internals into Wan; if no, the
  VLM is the bottleneck and no interface helps. Phase 1 answers presence only.
- **Data.** 500 VBVR-Bench clips x 2 arms (blind = frame 1 only; oracle = frame 1 + TRUE final
  frame), Qwen3-VL-8B-Thinking hidden states at 8 taps, **generated answer tail only** (thinking
  block excluded), 8 relative-position bins, seeded 64-d projection, cross-fitted FWL
  residualization on first-frame + prompt, 5-fold GroupKFold over the 100 families, 1000
  within-family permutations. Effective n is **100 families, not 500 clips**.

- **THE RESULT — same target (oracle SUMMARY = the future fact in words), so directly comparable:**

  | source -> oracle SUMMARY | s_hat | z |
  | --- | --- | --- |
  | blind **TEXT** | **+0.1074** | **+10.33** |
  | blind **HIDDEN** | +0.0211 | +2.35 |
  | text sham | -0.0181 | -1.76 |
  | hidden sham | -0.0069 | -0.81 |

  Both beat their shams, so both effects are real — but **the blind model's WORDS predict the
  future fact ~5x better than its INTERNAL STATES do**. The premise of hidden-state
  conditioning is that the internals hold what the writing loses; measured, the reverse is
  true. Since the writing is worth **-0.006** on Wan, hidden-state conditioning has **no
  headroom over text conditioning**, and text conditioning does nothing.
  **=> Do NOT build the connector. The VLM is the bottleneck.**

- **Why this is not a bad-representation artifact.** (a) After row-space reduction both sources
  have identical capacity (<=400 columns at n_train=400), so text does not win on
  dimensionality. (b) `A_selftext` (oracle hidden -> oracle's own text) scores **z=+16.85**
  under the *same* representation — when information is present, this pipeline extracts it.
  The deficit is in the information, not the instrument.

- **The primary preregistered tests were VOID, and the fault was the target.** Test A (oracle
  hidden -> DINOv2 final-minus-first) gave z=-0.14 and Test B (blind -> same) z=+0.68. The
  diagnostic `A_text` explains both: the **oracle's own text**, known-good (+0.09 on Wan),
  predicts that visual target at only **z=+1.51**. Nothing expressible in language reaches it.
  PF-0 passed at z=+18.11 because it validated *picture -> picture*, which never exercised the
  language->picture bridge A and B depend on — exactly the "positive control that passes
  trivially" the prereg warned about. My target choice, not the VLM, voided those tests.

- **Similarity is NOT evidence of shared usable content — demonstrated.** Blind and oracle TEXT
  agree at **z=+16.18** and survive their sham (+0.157 vs -0.027), yet blind text is worth
  -0.006 on Wan and oracle text +0.09. So the hidden-space Test C (z=+3.39) cannot be read as
  "blind carries oracle-like plan content": it is a weaker version of a text-space effect that
  is provably worthless. Visible in the raw text — blind describes the OPENING frame ("a
  horizontal line of blue shapes... in perfect order"), oracle names the CHANGE ("a red circle
  surrounds the large blue square"). The agreement is about the present.

- **Prereg deviation D2 was justified on a claim that did not reproduce.** The rank-8 cell was
  said to detect a perfect source at only z=+2.1; measured, rank-8 gives **z=+15.80** and the
  whole 8-cell lattice spans 14.2-18.1. Rank was never the limitation. PF-0 selected rank 64
  empirically (z=18.11), so no harm, but the stated rationale was wrong.

- **ThinkJEPA transfer is questionable (2026-08-05).** Their VLM branch is uniformly sampled
  across the observation window — it watches *motion*. The paper states it is restricted to
  observed frames "to avoid future-frame leakage" (fetched summary, NOT verified against the
  methods text — treat as probable, not established). Even clean, their VLM extrapolates from
  observed dynamics while ours must infer everything from ONE still frame, and VBVR's protocol
  provides only that one frame at inference. The ingredient that plausibly makes ThinkJEPA work
  may be unavailable in our task, which would explain this whole negative chain.

- **Instrumentation bugs found and fixed this run:** (1) `thinking_budget` was silently dropped
  from `SamplingParams`, so 69% of clips never emitted `</think>` and the first extraction kept
  only 155/500 clips — 150 GB discarded and re-run; a **closure gate** now fails the job below
  90%. (2) `assert_parity` rejected any GPU-product difference while both arms legitimately span
  A100 SXM4/PCIe — would have hard-failed after a full extraction; now compares architecture.
  (3) `build_features` validated one manifest per arm instead of every record.
- **Artifacts:** `/outputs/analysis/plan_probe/{features_v2.npz,shards/,targets.npz}`,
  `/outputs/vbvr-bench/vlm_cache/planprobe/` (45 GB, 500x2 clips),
  `src/think_gen/planprobe/`, `scripts/analysis/plan_probe/`, `docs/hidden-state-probe-prereg.md`.

## 2026-08-03 — ALL HISTORICAL BASELINES RE-SCORED on the repaired EvalKit

- **Why:** the crash-to-zero defects (see bug 5 below) were present in every VBVR number this
  project has ever recorded, and they bias UNEVENLY across arms, so cross-run comparisons made
  on the old numbers were not valid. All 12 full-500 runs with videos still on the PVC were
  re-scored with `opencv-python-headless<5` + the `safe_distance` import fix.
- **Result (Overall, sorted; `was` = pre-fix):**

  | run | ID | OOD | Overall | was | delta |
  | --- | --- | --- | --- | --- | --- |
  | oracle-plan-ceiling | 0.7085 | 0.6325 | **0.6705** | 0.6216 | +0.0489 |
  | a14b-vbvr-100k | 0.7054 | 0.5469 | **0.6261** | 0.5739 | +0.0522 |
  | shuffled-plan-control | 0.5940 | 0.5982 | 0.5961 | — | (new) |
  | reorg-lora-s24990-rp | 0.6417 | 0.5437 | 0.5927 | 0.5461 | +0.0466 |
  | ti2v5b-lora-100k | 0.6631 | 0.5101 | 0.5866 | 0.5704 | +0.0162 |
  | blind-plan-arm | 0.6206 | 0.5403 | 0.5805 | — | (new) |
  | ti2v5b-fullft-24990-native | 0.6594 | 0.4987 | 0.5791 | 0.5636 | +0.0155 |
  | reorg-lora-s24990 | 0.6623 | 0.4848 | 0.5736 | 0.5289 | +0.0447 |
  | vlmcond-lora-100k | 0.6286 | 0.5046 | 0.5666 | 0.5508 | +0.0158 |
  | ro-full-sp15 | 0.6135 | 0.4975 | 0.5555 | 0.5138 | +0.0417 |
  | ro-full-sp05 | 0.6167 | 0.4828 | 0.5497 | 0.5096 | +0.0401 |
  | ro-aligned-sp15 | 0.6255 | 0.4648 | 0.5452 | 0.4997 | +0.0455 |
  | a1-full-sp15 | 0.5921 | 0.4818 | 0.5370 | 0.4945 | +0.0425 |
  | a1-full-sp05 | 0.5814 | 0.4688 | 0.5251 | 0.4833 | +0.0418 |
  | ti2v5b-base-native-full | 0.3339 | 0.2713 | 0.3026 | 0.2955 | +0.0071 |

- **Corrections span +0.0071 to +0.0522 — NOT a constant offset, so rankings moved.**
  1. **"A14B ties the 5B LoRA" is RETIRED.** A14B **0.6261** vs 5B LoRA **0.5866** = +0.0395,
     where the old numbers showed +0.0035 (a tie). Update the eval-comparison framing.
  2. `reorg-lora-s24990-rp` (0.5927) now outranks the plain 5B LoRA (0.5866).
  3. `ro-aligned-sp15`, recorded as a DEFINITIVE NEGATIVE at 0.4997, is 0.5452 — still clearly
     below plain LoRA, so the negative conclusion HOLDS, but the deficit halves (-0.0707 -> -0.0414).
  4. The **s_P ordering is UNCHANGED**: sp15 (0.5555) > sp05 (0.5497), same direction as the old
     0.5138 > 0.5096. (An intermediate read suggested a flip; that was a STALE `.results.log`
     from a wedged job, not a result — always md5 the log against its `.PRE-EVALKIT-FIX` backup
     before believing an unchanged delta.)
  5. **The base model moved LEAST (+0.0071)** — the expected control: degraded base video rarely
     triggers the line-detection crash. Correction magnitude tracks output quality, which supports
     the content-correlated-bias mechanism (the bug preferentially zeroed the BETTER arms).
- **Caveat:** mean-level only for 10 of 12. The ephemeral-results bug destroyed their per-clip
  JSONs, so no paired tests are recoverable against them; only `ti2v5b-fullft-24990-native` had
  one (re-score verified SURGICAL: 10 recovered, 0 drifted). Every run from now on persists
  per-clip data.
- **Artifacts:** `/outputs/eval/<run>.results.log` (+ `.PRE-EVALKIT-FIX` backups for all 12),
  per-clip JSON under `/outputs/tools/VBVR-EvalKit/evaluation_results/`,
  `scripts/eval/verify_rescore.py`.

## 2026-08-03 — BLIND + SHUFFLED ARMS: correctness pays IN-DOMAIN; the OOD gain is generic prose

- **Goal:** two questions the oracle ceiling left open. (1) How much of the oracle's +0.0839
  does a *realistic* one-frame plan capture? (2) Is the oracle gain about plan CORRECTNESS or
  merely about feeding the DiT longer, richer final-state prose?
- **Config:** NO retraining, same plain-LoRA r32 `step-24990`, same 4x A100 native-res/seed
  generation, only the prompt map differs.
  - **blind** = `ENDSTATE` on the FIRST FRAME ONLY (no final frame) — the deployable condition.
  - **shuffled** = the oracle plans WITHIN-FAMILY DERANGED (500 records / 100 families, verified
    no clip kept its own plan). Only the plan record's `video` key is re-pointed, so each clip
    keeps its OWN task prompt and gets a SIBLING's plan. Length match to oracle is near-exact
    by construction: mean 719.0 vs 719.2 chars (0.03%), p50 678 vs 676, p90 1067 vs 1061.
    Blind is 747.2 (within 4%). Same vocabulary, schema and composition; only correctness differs.
- **Metrics (VBVR-EvalKit, 500 clips, paired, FAMILY-CLUSTERED SE):**

  | arm | ID | OOD | Overall | Overall vs plain | t |
  | --- | --- | --- | --- | --- | --- |
  | plain LoRA | 0.6631 | 0.5101 | 0.5866 | — | — |
  | blind | 0.6206 | 0.5403 | 0.5805 | -0.0061 | -0.31 (null) |
  | shuffled | 0.5940 | 0.5982 | 0.5961 | +0.0095 | 0.40 (null) |
  | **oracle** | 0.7085 | 0.6325 | **0.6705** | **+0.0839** | **3.78** |

- **RESULT 1 — the blind arm captures NONE of the headroom.** -0.0061 (t=-0.31), CI
  [-0.0452, +0.0329]. **oracle - blind = +0.0900, t=5.21, CI [+0.0558, +0.1243]** — the
  tightest, most significant contrast measured, and the only one whose CI EXCLUDES +0.05.
  It should be tightest: blind and oracle are matched on model, template, schema and length,
  differing ONLY in whether the VLM saw the true final frame (ICC 0.158, the lowest of any pair).
- **RESULT 2 — the correctness control PASSES, but relocates the effect.**
  **oracle - shuffled = +0.0744 overall (t=4.62)**, so a length/vocabulary/schema-matched but
  WRONG plan does NOT reproduce the oracle gain: the effect is CORRECTNESS, not prompt richness.
  BUT the split decomposition overturns the earlier reading:

  | contrast | ID | OOD |
  | --- | --- | --- |
  | shuffled - plain (wrong plan) | **-0.0691 (t=-2.26)** | **+0.0880 (t=+2.72)** |
  | oracle - shuffled (correctness only) | **+0.1145 (t=4.73)** | +0.0343 (t=1.72, n.s.) |

  **A WRONG plan significantly HURTS in-domain and significantly HELPS out-of-domain**, netting
  ~0. So the oracle's OOD gain (+0.1223) is mostly reproduced by a plan about the wrong clip
  (+0.0880); the correctness-attributable OOD effect is only +0.0343 and **not significant**.
  Correctness pays almost entirely **IN-DOMAIN** (+0.1145, t=4.73).
  **This CORRECTS the 2026-08-02 entry's claim that "the OOD gain carries the result".** It does
  not: OOD responds to generic structured final-state prose regardless of whether it is true,
  while in-domain is where a *correct* plan is rewarded and a *wrong* one is punished. Plausible
  mechanism (not proven): OOD generations lack any usable notion of "what a completed scene
  looks like", so any well-formed end-state description supplies missing structure; in-domain
  the LoRA already has that prior, so a wrong plan actively misleads it.
- **Implication:** the DiT is NOT the bottleneck and the injection is NOT the bottleneck — a
  correct plan moves it decisively. The **one-frame VLM does not produce plans with usable
  future-state content**. That is precisely the question `docs/hidden-state-probe-prereg.md`
  is built to answer, so the probe is now the critical path (heading for its cell C2 `[VLM]`
  or C3 `[SIGNAL]`). Also note: any future arm must report ID and OOD SEPARATELY, since an
  OOD-only gain is now known to be achievable with no correct information at all.
- **Artifacts:** `/outputs/eval/{blind-plan-arm,shuffled-plan-control}/` + `.results.log` +
  persisted per-clip JSON under `/outputs/tools/VBVR-EvalKit/evaluation_results/`;
  blind text `/outputs/vbvr-bench/plan_text/endstate_blind/`, shuffled
  `…/endstate_oracle_shuffled/`, maps `prompt_map_{blind,shuffled}.csv`;
  `scripts/data/shuffle_plan_text.py`, `k8s/job-blind-bench-text.yaml`.

## 2026-08-02 — ORACLE-PLAN CEILING: a perfect plan lifts VBVR by +0.084 (t=3.8 clustered)

- **Goal:** the gating question for the whole VLM->WAN conditioning thesis — *if the plan
  were PERFECT, does the DiT score better at all?* Every prior arm was null/negative
  (NO_SIGNAL probe; aligned run 0.4997; s_P sweep 0.4833-0.5138, all below plain LoRA
  0.5704), and Physics-IQ (2501.09038) warns video generators' physical understanding is
  "unrelated to visual realism", so a null here would have killed the thesis and pivoted
  us to VideoRLVR.
- **Config:** NO retraining. Existing plain-LoRA r32 `step-24990` evaluated with
  oracle-augmented prompts via the new `run_vbvr_bench.py --prompt-map`. Oracle text from
  the new `ENDSTATE_ORACLE` variant (= `ENDSTATE` verbatim, only the observation changed:
  the VLM SEES the true final frame; output schema byte-identical, locked by tests).
  Composition identical to the planned training arm (`build_plan_metadata.py --mode
  augmented --plain-frac 0`), 4x A100 shards, native res, seed 1.
- **Metrics (VBVR-EvalKit, 500 clips, PAIRED per-clip).** BOTH arms re-scored on the
  crash-fixed scorer (see bug 5) — the first-pass numbers were contaminated and are struck
  through below:

  | split | plain LoRA | oracle | delta | t (clustered) | t (iid, WRONG) |
  | --- | --- | --- | --- | --- | --- |
  | In-Domain | 0.6631 | 0.7085 | +0.0455 | 1.85 (n.s.) | 2.85 |
  | Out-of-Domain | 0.5101 | **0.6325** | **+0.1223** | **+3.36** | 5.41 |
  | **Overall** | 0.5866 | **0.6705** | **+0.0839** | **+3.78** | 6.02 |

  **STANDARD ERRORS ARE FAMILY-CLUSTERED.** VBVR-Bench ships 5 clips per generator family
  sharing a generator, task and difficulty, so they are NOT 500 independent units. Measured
  ICC of the per-clip deltas = **0.382**, inflating the SE by **x1.59** (CR1, 100 clusters,
  t_99). The iid column is what `compare_vbvr_runs.py` reported before the fix and is
  overstated throughout; `paired_stats()` now clusters by default and prints both.
  Overall 95% CI = **[+0.0399, +0.1279]**, which excludes zero and the +0.02 "thesis dead"
  boundary but **straddles the +0.05 "plan matters" boundary** -> the pre-registered verdict
  is AMBIGUOUS between WEAK and PLAN-MATTERS, not a clean pass. **In-Domain is NOT
  significant** under clustering (CI includes zero); the OOD gain carries the result.
  This makes the shuffled-plan control decision-relevant rather than a formality. 257 clips
  improved / 154 worsened / 89 unchanged. By category: Perception **+0.1470**,
  Knowledge **+0.0961**, Abstraction +0.0770, Spatiality +0.0740, Transformation -0.0049.
  (Superseded first pass: plain 0.5704 / oracle 0.6216 / delta +0.0512 t=3.36, with an
  apparent ID *regression* -0.0232 and a Knowledge collapse -0.149 — **both were scorer
  crash artifacts**, see bug 5. Nothing about the model changed between the two passes;
  only the scorer was repaired.)
- **Result: WORKED, with a caveat — the conditioning thesis is NOT dead.** The OOD gain
  (+0.1223, t=3.36) is the largest single number here, but **see the 2026-08-03 entry: the
  shuffled control shows most of that OOD gain is NOT correctness-specific** (a WRONG plan
  buys +0.0880 of it). The correctness-attributable effect lives in-domain. The first pass's
  apparent ID *regression* was crash noise and is gone, though ID does not reach significance
  against plain either (t=1.85) — it does against the length-matched shuffled control
  (+0.1145, t=4.73), which is the right comparator for "does correctness help".
  Transformation is the one flat category (-0.0049): a perfect end-state description does
  not help the DiT render the *process* of change.
- **BONUS FINDING — the strict VLM judge is disproven.** The oracle quality gate scored
  only 0.7217 (vs the deployed plans' 0.541). Investigating: pulled the actual frames and
  hand-verified two 0.000-scored families — `O-24` (oracle correctly read the on-screen
  text "Chain stopped at Domino #2") and `G-47` (agent in the red door, keys collected).
  Both descriptions are correct; the judge is wrong. Ruled out the score parser
  (`unparsed=0`) and the "restating image 1" rubric clause. **=> the 0.541 headline and
  the "38% flatly wrong" figure are substantially judge artifact** (~19 of those 38 points
  are the judge's own false-negative rate). EvalKit (rule-based) is unaffected.
- **Bugs found + fixed (all latent, all would have corrupted future runs):**
  1. `section()` leaked the next section's lead-in article -> "… between them. **The.**"
     shipped as conditioning text (36/500 -> 2/500). Same code feeds all 99,958 train plans.
  2. Eval templates pinned **neither** DiffSynth nor transformers; PyPI drifted to
     transformers 5.14.1 -> `DTensor` ImportError on torch 2.4.0, killing every lane. Now
     pinned to DiffSynth `a205acb` + `transformers<4.57`, with a version echo at startup.
  3. Score job wrote per-clip results to the pod's **ephemeral** filesystem -> every scored
     run silently lost the data needed for a paired test. Now persisted to the PVC.
  4. Changing `--shards` desynchronises the scorer (wait-count is baked in at render time):
     it waited for 8 markers against 4 shards and would have burned 12h.
  5. **EvalKit booked crashed clips as score 0.0** instead of failing loudly — two distinct
     defects. (a) `Out_of_Domain_50_part1.py` calls `safe_distance()` twice but never
     imports it -> `NameError` on every `G-24` clip, in BOTH arms; a genuine upstream bug,
     version-independent. (b) EvalKit pins only `opencv-python>=4.5.0`; PyPI moved to cv2
     5.x, where `HoughLinesP` returns `(N,4)` instead of `(N,1,4)`, so
     `x1,y1,x2,y2 = line[0]` raises "cannot unpack non-iterable numpy.int32". Fixed by
     adding the import (patched copy on the PVC, `.orig` kept) + pinning
     `opencv-python-headless<5` and `numpy<2`, installed LAST so nothing overrides them.
     **The bias was uneven across arms** — the fix recovered **35** oracle clips vs **10**
     plain, so it was not a wash: it suppressed the oracle arm ~3x harder and manufactured
     both the fake ID regression and the fake Knowledge collapse. Recovered families score
     0.54-0.90, i.e. they were never bad clips, just unreadable ones.
     Verified surgical by `scripts/eval/verify_rescore.py` (new, +12 tests) over all 500
     clips in each arm: **0 newly-zero, 0 drifted, max |delta| 2.2e-16** — the repair only
     ever un-crashed clips and left working ones bit-identical, so comparing across the fix
     is legitimate. 17 oracle / 32 plain clips remain 0.0 and are GENUINE (`error=None`,
     `task_specific=0.0`, zero in both passes; `O-5` symbol-deletion is 0/5 — a real
     capability wall).
     **Consequence beyond this run:** this is the 2nd unpinned-dependency corruption in one
     session (after transformers/DTensor). Any think-gen VBVR number scored on unpinned cv2
     is suspect and not comparable to these; the historical baselines (full-FT 0.5636, A14B
     0.5739, muted vlmcond 0.5508, aligned 0.4997, s_P sweep) were never re-scored.
- **Caveats:** the oracle sees the answer BY CONSTRUCTION — this is a ceiling, not a
  deployable result. Hardware confound remains (baseline A6000+offload vs oracle A100
  no-offload); too small to manufacture +0.08 but worth a plain-on-A100 control.
  The shuffled-plan control separates "correct plan helps" from "longer prompt helps"
  (`scripts/data/shuffle_plan_text.py`, built + tested) — but the **blind-plan arm
  subsumes most of it** and is the better control: blind and oracle share the same prompt
  template, schema and composition, differing ONLY in whether the VLM saw the true final
  frame, so it holds length/format roughly fixed while varying correctness (verify the
  length match when it lands).
- **Artifacts:** `/outputs/eval/oracle-plan-ceiling/`, `.results.log`,
  `/outputs/tools/VBVR-EvalKit/evaluation_results/oracle-plan-ceiling/`,
  oracle text `/outputs/vbvr-bench/plan_text/endstate_oracle/`, prompt map
  `…/prompt_map_oracle.csv`; `k8s/job-oracle-bench-text.yaml`,
  `k8s/job-vbvr-eval-gen-a100.yaml`, `scripts/eval/compare_vbvr_runs.py`,
  `scripts/eval/verify_rescore.py`. Pre-fix scorings preserved for audit as
  `/outputs/tools/VBVR-EvalKit/evaluation_results/{oracle-plan-ceiling,ti2v5b-lora-100k}.PRE-EVALKIT-FIX/`
  and `/outputs/eval/*.results.log.PRE-EVALKIT-FIX`.

## 2026-07-10 — S0 plumbing + E0 kill-test: June root causes fixed

- **Goal:** validate the S0 plumbing (mean-centering + zero-init `out_vlm` + k/v
  warm-start + 0.01 LayerScale, replacing the dead scalar gate) before any long run.
- **E0a** (overfit, 2×A100, bridge-only, plain loop → exact grads): **gradient
  deadlock FIXED** — all connector+branch grad groups nonzero (June: exactly 0.0);
  **86% loss drop** (0.0215→0.0030) with the DiT frozen (only the branch could fit
  it); no NaN. (kill-gate between_cos/within_cos/dose "fails" were artifacts of a
  4-same-generator overfit + bridge-mode; not plumbing.)
- **E0b** (real `train_vlm_cond.py`, 2×A100, ZeRO-1, 512 diverse clips, DeepSpeed):
  **connector collapse FIXED** — between-clip cosine **1.0→0.47→0.54** on diverse
  clips (June stuck at 1.0000; centered −0.33→−0.11); **branch opening** — dose
  **0→0.27→0.45→0.54** as `out_vlm` learns off zero (June frozen ~1e-3);
  grad_norms captured under ZeRO-1 (grad-hook path works); ran 205 steps clean on
  the real stack = integration verified.
- **Residual:** `within_clip_token_cos ≈ 0.999` — 128 latents mean-pool (attention
  dilution); → **S3 lever (128→64 latents)**, not blocking.
- **Failure noted:** E0b **OOMKilled (host RAM)** at step 205 — I'd cut mem 160→110Gi
  to ease scheduling; too low. **S1 must keep ≥160Gi** (the shared template default;
  don't apply the lean render). Also pinned `transformers>=4.49,<5` (unpinned pip
  pulled 5.13.0 → broke model load vs DiffSynth a205acb).
- **Verdict:** ✅ both June root causes (dead gate, collapsed connector) resolved;
  plumbing is live, non-collapsed, gradient-flowing, integrates on the real stack.
  **GO to S1** (5k triage, text-dropout A/B 0%/50%, winner-rule gates).
- **Artifacts:** commits `1cde5c3`/`8325d60`/`198ce5e`; `/outputs/analysis/e0a/`,
  `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-bridge-smoke/conditioning_metrics.jsonl`.

## 2026-07-08 — VLM-cond RCA: why the LoRA run regressed (deep analysis, no training)

- **Goal:** root-cause the 0.5508-vs-0.5704 regression beyond the Tier-0 "gates never
  opened" readout: is the VLM sending valid tokens, can WAN receive them, what fixes
  are literature-grounded.
- **Method:** code audit + 4 literature sweeps (~25 primary sources) + cluster
  forensics on the real caches/checkpoint (`scripts/analysis/{vlm_cache_stats,
  connector_forensics,pipe_probe}.py`, results `/outputs/analysis/*.json`, A6000
  helper pod).
- **Findings (full doc: `docs/vlm-conditioning-rca.md`):**
  1. **VLM tokens are valid**: 5-NN task-ID 90–100% (24 tasks × 5, chance 4.2%) from
     mean-centered pooled features — every region incl. think. Signal buried under Qwen
     massive activations (top dim 200–550× median, cross-clip CV ~0.01) + anisotropy
     (raw cos up to 0.996).
  2. **Trained connector is ~100× MORE collapsed than random init** (per-clip output
     variation 23% → 0.21%): training actively muted the branch (Adam turns the tiny
     gate-leaked but consistent "reduce injected noise" gradient into full-size steps).
  3. **Gradient starvation exact**: at gate=0, upstream grads are literally 0.0 on the
     real pipeline; at 0.1 the bridge trains (grad probe).
  4. **Magnitude mismatch**: attn_vlm is 76–364× attn_text pre-gate → trained gates
     injected a 1–23% constant-bias distractor; gate=1 init would explode; correct
     scale ≈0.01 (SANA). Attention over the 128 latents is uniform to 3 decimals
     (=ln 128) — effective conditioning was ONE constant token.
  5. June-24 overfit "validation" was a false positive (per-step flow-matching loss
     variance 0.037–0.059 at fixed weights; DiT frozen + gate 0 ⇒ nothing could learn).
- **Verdict:** compound failure — zero-init scalar gate (plumbing) × signal redundancy
  (text+first-frame suffice ⇒ no positive pressure) × missing feature rescue
  (norm-before-projection). Fix needs all three: IP-Adapter-style branch (no scalar
  gate, zero-init out-proj, k warm-start, ~0.01 scale), text-dropout 50% phase-1
  bridge-only training, RMSNorm+centering before projection, mid-layer taps,
  bidirectional refiner, utilization instrumentation. Roadmap E0–E4 in the doc.
  **Prefill-only run should NOT be resumed as-is** (same dead architecture;
  ThinkJEPA ablation: single-stream guidance can be worse than none).
- **Artifacts:** `docs/vlm-conditioning-rca.md`, `scripts/analysis/*`,
  `/outputs/analysis/*.json`, this branch.

## 2026-06-27 — VLM→WAN conditioning: 100k feature extraction (8B, vLLM, v2 two-stage) + connector reader

- **Goal:** extract frozen reasoning features for the whole 100k VBVR train set to condition TI2V-5B (Approach B), then make the connector/dataset/eval read them.
- **Config:** **Qwen3-VL-8B-Thinking** (d_vlm 4096, 36 layers). vLLM continuous-batching generation + HF `output_hidden_states` re-encode (byte-identical tap). `</think>` forced at **thinking-budget 512** (vLLM `ReasoningConfig`), `max_new_tokens 3072`. Tap **`multi_with_final`** → `[0,5,10,15,21,26,31,36]` (8 layers, final included). **v2 two-stage cache** per clip from ONE causal forward: prefill view (image+instr+first-16 think) + post-gen view (last-768 think), shared context stored once, tagged by an int8 `stage_mask` (bit0 prefill / bit1 postgen / 3 both). **8 shards × 1 A100**, no tolerations (nodeAffinity only), resume-safe by cache existence.
- **Artifacts:** caches `/outputs/vbvr/vlm_cache/qwen3vl8b-planning-100k/` (`hidden [8,T,4096]` bf16 + `stage_mask`); `scripts/data/extract_vlm_features_vllm.py` + `scripts/data/launch_vlm_extract_vllm.sh` (defaults now reproduce this run); `src/think_gen/{conditioning,connector,wan_patch}.py`; `k8s/job-vlm-extract-vllm.yaml`.
- **Metrics:** ~99,901 / 99,958 clips cached (~57 hard failures), **100% `</think>` closure**, **~12.3% answer-truncation** (`finish_reason=length`), ~12.3 h wall on 8×A100, ~120–127 MB/clip → ~12.7 TB.
- **Connector v2 reader:** added a learned **stage embedding** (alongside layer + region embeddings) so the Perceiver weights prefill vs post-gen views (research-backed prefill-dominant); `stage_mask` threaded loader → `model_fn` → `set_features` → connector, and into `prime_inference_features` for eval. Backward-compatible with v1 (stage_mask optional). **46 tests pass.**
- **Deep research (CoT hidden-state info loss):** for the truncated ~12%, info loss is small/largely redundant with the byte-identical prefill view — re-extraction at a higher cap is a low-priority *optional* improvement, not a necessity (prefill carries 60–76% of the success signal; answer info emerges early + distributed; continued reasoning can overwrite a correct intermediate).
- **Cleanup:** removed the superseded 4B HF-extraction path (`launch_vlm_extract*.sh`, `job-vlm-extract.yaml`, `pod-vlm-extract-smoke.yaml`); standardized every default on 8B; fixed the conditioned-SFT job + `build_vlm_metadata.py` that still pointed at the deleted 4B cache.
- **Result:** ✅ extraction complete; connector/eval read v2. **Next:** conditioned SFT vs the matched no-VLM baseline, then VBVR-Bench.

## 2026-06-20 — Phase 5 COMPLETE: base vs full-FT vs LoRA VBVR-Bench `mean_score` (the baseline result)

- **The measured baseline (milestone hit).** Wan2.2-TI2V-5B on the balanced 100k VBVR, native-res leaderboard protocol, 500 samples (ID 250 / OOD 250):

  | Model | In-Domain | Out-of-Domain | **Overall** | vs base |
  |---|---|---|---|---|
  | base (zero-shot) | 0.3339 | 0.2572 | **0.2955** | — |
  | full-FT (step-24990) | 0.6594 | 0.4677 | **0.5636** | +90.7% |
  | LoRA r32 (step-24990) | 0.6631 | 0.4778 | **0.5704** | +93.0% |

- **LoRA ≈ full-FT, LoRA nominally ahead.** rank-32 LoRA (**161 MB** adapter, frozen 5B base) **0.5704** vs full-FT (**9.3 GB**) **0.5636** — +0.007 Overall, LoRA ahead on BOTH ID and OOD. Effectively a tie, with LoRA the cheaper-to-train/store/serve winner ⇒ clean SFT base for the planned RL stage. Per-category: LoRA wins **Transformation (0.571 vs 0.493)** + Abstraction (0.700 vs 0.684) + Knowledge; full-FT wins Spatiality (0.630 vs 0.596) + Perception (0.516 vs 0.482).
- **Fair comparator = the A14B paper's data-scale ablation (Table 4), NOT the 0.685 full-data SOTA.** A14B-LoRA **@100k = 0.623** (ID 0.701, OOD 0.545); our 5B (~0.57) reaches **~91% of the A14B-LoRA at the SAME 100k budget with ~3× fewer active params** (5B vs 14B-active). 0.685 is the 500k full-data ceiling (data-advantaged, ~10× our data — not a matched comparator). Our 0K→100k relative jump (+90–93%) exceeds the paper's A14B 0K→100k (0.371→0.623, +68%) since our base starts lower.
- **Eval mechanics + a fixed infra trap.** Sharded 8×A6000 native-res gen (`scripts/eval/launch_vbvr_eval.sh` → `job-vbvr-eval-gen.yaml`), then VBVR-EvalKit scoring. The K8s score-Jobs kept scheduling onto the wedged **`alveo.sdsu.edu`** cephfs node (`FailedMount` → `Init:0/1` for ~8h, never trips backoffLimit), so scoring was run on the **helper pod** `think-gen-jupyter`; rendered score jobs got a nodeAffinity excluding `alveo` + `k8s-chase-ci-05`. EvalKit cloned to **`/outputs/tools/VBVR-EvalKit`** (pre-staged → kills the runtime-clone fragility, the prior TODO).
- **Artifacts:** `/outputs/eval/ti2v5b-{base-native-full,fullft-24990-native,lora-100k}/` + `*.results.log`; checkpoints `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k{,-lora}/step-24990.safetensors` (full-FT pruned to 3 milestones: step-12500/20000/24990); wandb `sccn/think-get`; commit `32541c6` (LoRA path).
- **Result:** ✅ **Baseline established + measured.** Fine-tuning (either method) ~doubles the 5B base on VBVR-Bench; rank-32 LoRA matches full-FT at a fraction of the cost. Unblocks the project thesis (VLM→WAN conditioning, then VideoRLVR-style RL on this same base).

## 2026-06-19 — Base TI2V-5B VBVR-Bench `mean_score` (native res, leaderboard-protocol)

- **Goal:** first leaderboard-comparable **base** (zero-shot) `mean_score` with the corrected native-res harness — the number Phase 5's fine-tuned ckpt must beat. Supersedes the 0.1478 stretched probe AND a discarded 512²-capped run.
- **Config:** Wan2.2-TI2V-5B **base** (`DIT_PATH=""`), generate at **full native res** (`MAX_PIXELS=0`, up to 1024²) + GT frame count, seed 1, standard Wan negative prompt, fps 16, tiled, offload, 50 denoise steps (pipeline default = authors'). Sharded **8×(1-A6000) Indexed Job** → score with VBVR-EvalKit `run_evaluation.py` (`task_specific_only` → per-task rule score, flat per-sample mean).
- **Metrics (500 samples):** **In-Domain 0.3339 (250) · Out-of-Domain 0.2572 (250) · Overall 0.2955 (500).** Anchors: A14B base zero-shot 0.371; VBVR-Wan2.2 A14B-LoRA fine-tuned 0.685; Human 0.974. Sane — below the larger A14B base (5B vs 27B/14B-active), ID>OOD as expected.
- **Artifacts:** `/outputs/eval/ti2v5b-base-native-full/` (500 mp4) + `…-full.results.log`; formalized manifests `k8s/job-vbvr-eval-{gen,score}.yaml` + `scripts/eval/launch_vbvr_eval.sh` (commits `3e21fed`, `c4f9f05`).
- **What worked / failed + root cause:**
  - Native 1024² **fits the 46 GB A6000 with offload** (probe-verified); ~5m20s/video for 1024²/61f; ~46 GPU-h for 500 → 8-way shard ≈ done in a few h.
  - **OOM:** 5/8 shards OOMKilled at 32 Gi on the heaviest 1024²×~200-frame samples (peak just past 32 Gi *after* VAE decode) → bumped per-shard mem to **64 Gi** (`c4f9f05`); resume skipped the 124 already done; zero OOM after.
  - **SIGPIPE:** `find|head` under `set -o pipefail` aborted the old single-pod eval *before* scoring (only bites when >5 files exist) → fixed `(…|head)||true`.
  - **Per-node infra flakes (scoring):** `alveo.sdsu.edu` = wedged rook-cephfs mount (`FailedMount`); `k8s-chase-ci-05` = blocked GitHub egress (hung on `git clone EvalKit`). Fixed by pinning scoring to a proven gen node (mounts PVC + reaches GitHub). TODO: pre-stage EvalKit to the PVC to kill the runtime-clone fragility for Phase 5.
- **Result:** ✅ full pipeline proven (data → 8-shard native gen → EvalKit → `mean_score`). Base **Overall 0.2955**. Next: Phase 5 — eval the fine-tuned checkpoint with the *same* harness (`launch_vbvr_eval.sh --dit …`) and compare.

## 2026-06-19 — LoRA fine-tune launched (rank 32), concurrent with full-FT on the spare 4 A100s

- **Goal:** a LoRA baseline for Wan2.2-TI2V-5B on VBVR to compare against the full-FT run on identical data (same 100k, 384²/209, 1 epoch) — only the FT method differs (LoRA r32 @ lr 1e-4 vs full-FT @ lr 1e-5). Concurrent on the OTHER 4 A100s (8-A100 budget), full-FT baseline untouched.
- **Recipe = the VBVR authors' proven LoRA config** (`Video-Reason/VBVR-Wan2.2` → 0.685 on A14B), dense-5B-adapted: `--lora_base_model dit --lora_target_modules q,k,v,o,ffn.0,ffn.2 --lora_rank 32`, lr **1e-4**, 1 epoch. **Single adapter** (TI2V-5B is dense — no dual high/low-noise experts, no `--min/max_timestep_boundary`, which are the only A14B-MoE-specific parts).
- **DiffSynth gotcha (verified in the pinned `a205acb` source):** full-FT→LoRA is a one-flag swap (`--trainable_models dit` → the three `--lora_*` flags). **There is NO `--lora_alpha` CLI flag** — alpha is hardwired = rank (scale 1.0). The VBVR authors also left alpha=rank=32, so we match their recipe exactly with zero patching.
- **Smoke (TEST_LIMIT=500, spare 4 A100) — PASSED end-to-end:** flags parsed at `a205acb`, ran all 125 steps to `Succeeded`, **~1.6–2.0 s/it** (faster than full-FT's ~2.8 — frozen 5B base), wandb logged. **Adapter = 154 MB** (vs full-FT's ~10 GB → confirms LoRA, not full weights). `accelerate_state` = **44 GB** (vs ~89 GB full-FT: DeepSpeed still checkpoints the frozen base, but no full-model Adam state) ⇒ each save stalls **~130 s** (vs ~267 s). So `SAVE_STEPS=1000` (~25 saves ≈ ~54 min over the run), `KEEP_CKPTS=0` (154 MB adapters are cheap to keep).
- **Code/infra:** new `k8s/job-wan-ti2v-5b-lora.yaml` (clone of baseline; ZeRO-2/staging/clean-resume/resources all preserved). Eval LoRA path: `run_vbvr_bench.py` `--lora-path`/`--lora-alpha` (base DiT + `pipe.load_lora`, mutually exclusive with `--dit-path`) + `job-vbvr-eval.yaml` `LORA_PATH`/`LORA_ALPHA`. Monitor armed on the LoRA job (hourly, AUTO_REDEPLOY, own status log `/tmp/think-gen-lora-status.log`).
- **Artifacts:** `k8s/job-wan-ti2v-5b-lora.yaml`, `scripts/eval/run_vbvr_bench.py`, `k8s/job-vbvr-eval.yaml`; output `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k-lora`, wandb `sccn/think-get`. **Pending:** LoRA epoch completion + Phase 5 3-way `mean_score` (base / full-FT / LoRA).

## 2026-06-19 — 100k run live: workers throughput, measured save cost, ckpt retention, monitor auto-resume

- **Workers fix confirmed on the live run:** with `--dataset_num_workers 8` (spawn) the GPUs sit at **99–100% util** (no longer bursty), **~1.92–2.0 s/it** (vs `num_workers=0` ~2.93), VRAM 60/80 GB ⇒ now **compute-bound**, ~14 h/epoch (100k clips × full native frames). One residual inefficiency: per-step time swings 2.0→2.9 s/it + a rank can sit at "100% util" / low power = **variable-clip-length load imbalance** (batch-1, no length bucketing → ranks idle at the all-reduce waiting on the longest clip). Inherent to DiffSynth's batch-1 design.
- **Checkpoint save cost — MEASURED (not estimated):** each save froze training **~267 s (~4.4 min)** — step 499→500 elapsed jumped 961 s→1228 s (the ~89 GB `accelerate_state` flush + `os.sync`, GPUs idle by design so the next decode hits a quiet cephfs). At `SAVE_STEPS=500` that is **~50 saves ≈ ~3.7 h of pure stall (~22% of wall-clock)**.
- **Config diffs for NEXT runs (NOT applied to the running job):** **`SAVE_STEPS` 500→2000** — the middle hedge, chosen over 5000 because the cluster's been failure-heavy (3 in ~8 h): ~13 saves ≈ ~58 min stall (vs ~3.7 h at 500, ~22 min at 5000) and ≤2000 steps ≈ ~1.1 h redo/failure (vs ~17 min at 500, ~2.7 h at 5000). **Checkpoint retention `KEEP_CKPTS=2`** via a background shell pruner in the job (`ls -t step-*.safetensors | tail -n +3 | xargs rm`) — DiffSynth has no built-in retention; resume uses `accelerate_state` not the weight files, and mtime-newest are kept so the mid-write file is safe. Pruner is decoupled from the clean-resume patch (no risk to it).
- **PVC cleanup:** deleted 6 stale checkpoint dirs (`wan21-1p3b-smoke`, `_ti2v5b-step250-bak`, `_vram_probe`, `…-baseline`, `…-baseline-v2`, `…-baseline-clean`) via a dedicated CPU-only pod with a keep-guard ⇒ **~264 GB freed**; only `wan22-ti2v5b-vbvr-100k` remains.
- **Monitor upgrades (`watch_training.sh`):** **hourly** steady-state (`SLOW_INTERVAL=3600`) + **`AUTO_REDEPLOY=1`** — on `backoffLimit` exhaustion the watcher delete+applies the Job (resume via clean-resume) up to `MAX_REDEPLOYS=3`, then escalates. Genuine code bugs still escalate first (fatal-pattern grep); dropped benign `Killing subprocess`/`terminate called` from that grep (preemption teardown noise → was false-escalating).
- **Test harness added:** `k8s/job-wan-ti2v-5b-test.yaml` — faithful baseline clone (distinct name/label/`OUTPUT_PATH`, `backoffLimit 0`, `TEST_LIMIT`-row subset, `SAVE_STEPS=250`) to test config changes on the **spare 4 A100s** without ever touching the running baseline (owner rule: 8-A100 budget = 4 baseline + 4 test; never release a running slot to test).
- **Cluster churn (external, auto-recovered):** 4 pods today — `22blr`/`rxjgw` **preempted** (opportunistic contention / reserved-node reclaim), `sf5hc` died to a **NODE FAILURE** (`gp-engine.usd.edu` NotReady: unhealthy A100 devices + cephfs CSI driver deregistered), `vk85j` resumed on a healthy node from the banked **step-1000** checkpoint. backoffLimit + clean-resume handled every one with no manual action.
- **Artifacts:** `k8s/job-wan-ti2v-5b-baseline.yaml`, `k8s/job-wan-ti2v-5b-test.yaml`, `scripts/monitor/watch_training.sh`; output `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k`, wandb `sccn/think-get`. **Pending:** epoch completion + Phase 5 (fine-tuned vs base `mean_score`).

## 2026-06-18 — Perf profile + DataLoader workers (spawn) + corrupt-clip cleanup

- **Corrupt data:** the 100k run crash-looped at ~step 77 on a truncated G-134 mp4 (`moov atom not found`). A parallel `ffprobe` scan found **42 undecodable clips, all G-134** (the over-extracted gen from an interrupted earlier run). Dropped them ⇒ **99,958** verified clips. Lesson: `require_exists` checks presence, not decodability — scan decodability for a clean set.
- **Perf profile (`num_workers=0`):** GPUs bursty **0↔100%** (input-starved by synchronous imageio decode), **~2.93 s/it (~20 h/epoch)**, VRAM **~60/80 GB** (climbs 45→60 as ZeRO-2 optimizer state allocs). Bottleneck = data pipeline, NOT compute/VRAM. **`grad_acc=2` does NOT speed it up** (same total decode+compute; only changes effective batch / optimizer-step frequency).
- **Workers research (3 agents):** `--dataset_num_workers>0` IS supported + **version-independent** (pin `a205acb` is byte-identical to `main`/2.0.14 for the data code; imageio backend throughout — nothing to upgrade to). The old worker crash was the **cephfs read-timeout**, gone with NVMe staging.
- **Fix — spawn workers:** clean-resume patch **Anchor 4** swaps the DataLoader to `multiprocessing_context="spawn"` + picklable `operator.itemgetter(0)` collate (stock `lambda x:x[0]` can't pickle for spawn; `train.py`'s `__main__` guard makes spawn workers safe). **Verified cheaply on the helper pod** (`scripts/train/test_spawn_dataloader.py`): dataset pickles to ~48 MB (holds no model), 2 spawn workers decoded clips at 384²/native-frames. Lesson: pre-verify spawn-picklability on the helper, don't gamble a 4×A100 redeploy (and a stdin/no-guard test hangs — run as a guarded file).
- **Config:** `NUM_WORKERS=8`, CPU 8→12, mem 196→160Gi (16/196 queued Pending; lean ask schedules 4×A100 at priority 0 better — and don't release a *running* slot to test a change). Monitor consolidated: `watch_training.sh` auto-captures a GPU util/VRAM/throughput snapshot on first step + is patient on Pending (45 min).
- **Artifacts:** commits `9d27175` + monitor follow-up; `scripts/train/test_spawn_dataloader.py`; `k8s/job-wan-ti2v-5b-baseline.yaml`. **Pending:** workers throughput (run queued for 4×A100 at write time).

## 2026-06-18 — Phase 4 SCALE-UP: full 100k VBVR + node-local NVMe data staging

- **Goal:** train the baseline on the **full VBVR** (all 100 generators, not just G-1), and fix the cephfs instability that wedged the 10k run.
- **Data:** all 100 generators downloaded (`k8s/job-vbvr-download.yaml`, first 1000 `ground_truth.mp4` each; 7 gens over-extracted to 6–10k from earlier ⇒ ~159k on disk). `prepare_vbvr.py --per-generator-limit 1000 --require-exists` ⇒ **balanced `metadata.csv` = exactly 100,000 rows (1000/gen, 100 gens)**, verified with a real CSV parser (5000 prompts have embedded newlines → multi-line quoted fields; `cut`/line-tools corrupt the list — use `csv.DictReader`).
- **Root cause of the prior step-445 freeze (proven by live probe, not inferred):** cephfs **small-file/metadata latency**, not throughput. Single 200 KB read = 0.165 s, but 200 reads sequential = 36 s (~180 ms/file) and under load **one 200 KB read took 4m56s** → ranks wedged in uninterruptible `D` state. Writes are fine (~500 MB/s). The directory-per-sample layout at 100k files is the worst case.
- **Fix — node-local NVMe staging:** parallel `-P 32` reads beat cephfs per-file latency **~50×** (~294 files/s; ~6 min for 100k), and node-local NVMe is 2.6 GB/s / 1.7 TB free. So the job mounts a node-local `emptyDir` at `/localdata` (+`ephemeral-storage` 60/120Gi) and stages the balanced 100k cephfs→`/localdata/vbvr` at startup, then trains from there. `/dev/shm` RAM-cache was rejected (20 GB+ in RAM eats training headroom at 100k).
- **Staging bug found + fixed at launch:** first launch died with `cp: cannot make directory … File exists` — `cp --parents -P 32` **races** on shared parent-dir creation. Fixed: pre-create the dir tree single-threaded (`mkdir -p`), then parallel copy with **no `--parents`** (`tr '\n' '\0' | xargs -0 -P 32`); validated locally incl. a concurrent re-run (exit 0, trees match). A completeness gate aborts on a partial copy.
- **Config diffs vs 2026-06-17:** **1 epoch** (was 2; ~25k steps on 100k), **grad-accum 1** (clean-resume assumes it), `save_steps 500` (was 250), fresh output `/outputs/checkpoints/wan22-ti2v5b-vbvr-100k`. Kept: ZeRO-2, lr 1e-5, 384²/**209** (cap; 100k clips span 6–144f so zero truncation — the old 61 truncated ~36% of multi-gen clips), clean-resume + `os.sync` flush + decode-retry, priority-0 (no priorityClassName), `backoffLimit 10`.
- **Monitoring:** new skill `/monitor-think-gen-training` + `scripts/monitor/watch_training.sh` — adaptive 5→30 min checks, silent while healthy, escalates (and the agent redeploys from the latest checkpoint) on stall/crash/OOM/error.
- **Artifacts:** `k8s/job-wan-ti2v-5b-baseline.yaml`, `k8s/job-vbvr-download.yaml`, `scripts/data/prepare_vbvr.py`, `scripts/train/apply_clean_resume_patch.py`, `.claude/skills/monitor-think-gen-training/`; commit `4867c79` + the staging-race fix; wandb `sccn/think-get`.
- **Result:** LAUNCHED + staging-path validated end-to-end (deps install, clean-resume patch applies, dataset stages to NVMe). **Pending:** training loss/throughput on 100k + Phase 5 (fine-tuned vs base `mean_score`).

## 2026-06-17 — Phase 4 TRAINING (config resolved after a long debug saga)

- **Result:** Wan2.2-TI2V-5B full-FT is **training** at **~2.77 s/it on 4×A100 (ZeRO-2)** (~1h52m/epoch). Reached step 726+ and saves checkpoints; resumes the newest checkpoint across preemptions and accumulates progress.
- **WORKING config (`k8s/job-wan-ti2v-5b-baseline.yaml`, commit `28bbf61`):** ZeRO-2 (`zero3_init_flag=false`), accum=1 (eff batch 4), lr 1e-5, 2 epochs, 384²/61, `dataset_num_workers=0`, NO gradient_clipping, `save_steps 250`, **RESUME=1** (auto-resume newest ckpt), `backoffLimit 20`. wandb `sccn/think-get`.
- **Root causes of the saga (all my additions on top of the proven recipe, NOT the recipe):**
  1. **`--dataset_num_workers > 0` crashes** — imageio-ffmpeg spawns ffmpeg in forked DataLoader workers → `OSError: Could not load meta information`. Use **0** (DiffSynth default; decode in main process). Data is clean (120/120 imageio reads OK).
  2. **Auto-resume × ZeRO-3 is broken** — DiffSynth `resume_from_checkpoint` does a plain `load_state_dict` in `__init__`, but ZeRO-3 leaves params `[0]`-partitioned → `size mismatch ... torch.Size([0])` crash-loop. Resume only works under **ZeRO-1/2 with `zero3_init_flag=false`**.
  3. **The "hang at step 1/2" was a FALSE ALARM** — GPUs were at 100% util; the **first DeepSpeed optimizer step for 5B lazily allocates ~60 GB optimizer state + a heavy first all-gather (several MINUTES)**. A monitor must be patient (don't flag a hang unless GPUs are *idle* for tens of minutes).
  4. **Preemption + no-resume** — the opportunistic node preempts ~every 30-60 min; without working resume each restart began at step 1 and the Job hit backoffLimit → Failed. Fixed by ZeRO-2 + `RESUME=1`.
- **ZeRO-2 vs ZeRO-3:** ZeRO-2 trains the same and is **faster** (2.77 vs 4.21 s/it; no per-layer param all-gather) and **supports resume**. DDP/no-ZeRO OOMs (5B AdamW ~80 GB/GPU).
- **Artifacts:** `/outputs/checkpoints/wan22-ti2v5b-vbvr-baseline/step-*.safetensors`; backup `/outputs/checkpoints/_ti2v5b-step250-bak/`. wandb `sccn/think-get`.
- **Next:** let it accumulate, then Phase 5 (eval the latest fine-tuned ckpt vs base on VBVR-Bench, native-res harness) for the baseline number.

## 2026-06-16 — Phase 4 LAUNCHED: hardened TI2V-5B full-FT + base eval re-run (native-res)

- **Goal:** launch the real baseline fine-tune with a proper researched config; re-measure the base number on the corrected (native-res) harness.
- **Training config (`k8s/job-wan-ti2v-5b-baseline.yaml`, commit `2c382e6`):** Wan2.2-TI2V-5B full-FT of `dit`, 4×A100 ZeRO-3 bf16. 384×384 / num_frames 61, lr 1e-5, 2 epochs, dataset_repeat 1 (10k G-1 samples → ~20k sample-views). **Per-GPU batch fixed at 1 (DiffSynth design, maintainer issue #501); GRAD_ACCUM=2 → effective batch 8.** AdamW/ConstantLR, weight_decay 0.01, gradient_clipping 1.0 (patched into ZeRO-3 cfg). save_steps 250 (~10 ckpts/epoch) + **auto-resume** from newest checkpoint (weights-only). dataset_num_workers 8. wandb on (entity `sccn`, project `think-get`). backoffLimit 6.
- **Batch-size finding (researched):** DiffSynth v2.0.13 == current `main` (`2c1794d`); no `--batch_size` (DataLoader `collate_fn=lambda x: x[0]`), intentional per maintainer; gradient accumulation is the sanctioned lever. musubi-tuner/finetrainers/CogVideoX allow batch>1 only via bucketing DiffSynth lacks.
- **Base eval re-run:** `job-vbvr-eval.yaml`, corrected native-res harness (LIMIT=0, 500 samples, 1×A6000-class) → `/outputs/eval/ti2v5b-base-native/` + `.results.log`. Supersedes the 0.1478 stretched-harness probe.
- **Infra:** removed `nautilus.io/reservation` NoSchedule toleration from all manifests; helper pod defaults to A6000 + 2 CPU/32Gi.
- **Status:** base eval Running (`rci-tide-gpu-07`); Phase 4 pod Pending for a non-reserved 4×A100. **Results pending** (training loss/VRAM/throughput, base `mean_score`) — log here when they land.

## 2026-06-16 — Data verification + resolution/preprocessing fix (no new training run)

- **Goal:** verify the downloaded VBVR data is correct, and check our preprocessing against the reference (`Video-Reason/VBVR-Wan2.2`) + industry practice before spending 4×A100 on Phase 4.
- **Data verified (helper pod, L40):** parquet = 1,000,000 rows / 100 generators; cols match `think_gen.data` constants. G-1 `metadata.csv` = 10,000 `video,prompt` rows, all paths resolve. **G-1 clips = 1024×1024 square, 16 fps, 64 frames, mpeg4.** VBVR-Bench = 250+250 leaf dirs, each `first_frame.png/prompt.txt/ground_truth.mp4` (bench is heterogeneous: 640×480@15fps … 1024²@30fps). **Format correct.**
- **Issue found (preprocessing, not data):** baseline job + eval harness used 480×832. DiffSynth's `ImageCropAndResize` = scale-to-cover + center-crop (no bucketing); forcing the square source into 480×832 **center-crops ~21% off every frame** (train), and `run_vbvr_bench.py` **anisotropically stretched** the square first-frame (eval). Both damage a spatial-precision dataset.
- **Reference recipe (authoritative):** `Video-Reason/VBVR-Wan2.2` trains **384×384 square / 209 frames** and evals at **native first-frame res + GT frame count**. Industry standard for res-mismatch = aspect-ratio bucketing; DiffSynth lacks it, so square-source→square-target (isotropic, no crop/stretch) is the clean fix.
- **Fix applied:** baseline job → **square 384×384, num_frames=61** (whole 64-frame G-1 clip); `run_vbvr_bench.py` + eval job → **native first-frame res + GT frame count** (`ImageOps.fit` cover+center-crop, `--max-pixels` cap for the 46 GB A6000). Lint + 5 tests pass.
- **Consequence:** the **0.1478** 8-sample base probe was produced by the old stretched/cropped harness → **superseded; re-measure** the base number with the corrected harness (re-stage `think-gen-src` to the PVC first).
- **Also:** helper pod now defaults to one A6000-class GPU + 2 CPU / 32Gi (was CPU-only) per owner pref.

## 2026-06-16 — Pipeline bring-up (Phases 0–3): data → train → eval proven on cluster

- **Goal:** stand up + validate the full WAN-on-VBVR pipeline end-to-end before the real baseline.
- **Phase 0 — infra:** `think-gen-outputs-pvc` (5 TB rook-cephfs) bound; A100 + `priorityClassName: opportunistic` scheduling validated.
- **Phase 1 — smoke train:** Wan2.1-T2V-1.3B full-FT on DiffSynth's example data (2×A100, ZeRO-3) → `Complete`, **checkpoint `epoch-0.safetensors` (2.84 GB)** on PVC. Validates the exact DiffSynth train path the TI2V-5B baseline uses.
- **Phase 2 — data:** VBVR (HF) parquet + tar `G-1_object_trajectory` extracted (10k samples) → `metadata.csv` (`video,prompt`, 10,000 rows, 0 skipped). VBVR-Bench eval set = 500 samples (`In-Domain_50` + `Out-of-Domain_50`).
- **Phase 3 — eval harness:** `run_vbvr_bench.py` (TI2V-5B I2V gen, shardable) + `job-vbvr-eval.yaml` → VBVR-EvalKit. **Validated** on an 8-sample probe (base TI2V-5B, In-Domain/Abstraction): **VBVR-Bench `mean_score` = 0.1478**. EvalKit ran clean (no missing deps).
- **Key data fact:** training metadata = `video,prompt`; image conditioning auto-derived from the video's first frame via `--extra_inputs input_image` (DiffSynth `train.py:70`).
- **Infra issues fixed (each surfaced by a real run):** base image lacked `git`/`ffmpeg`; missing `deepspeed`/`librosa`; `| tee` masked failures (`set -o pipefail`); private repo unclonable in-pod → think-gen staged to PVC (`/outputs/think-gen-src`); **modelscope ~1.5 MB/s → HF-prefetched local weights ~85 MB/s** (`--model_paths`/`--tokenizer_path`); 4-GPU A100 eval unschedulable → eval moved to **48 GB A6000-class** (generic `nvidia.com/gpu`, off the a100 quota).
- **Artifacts:** PVC `/outputs/{models,vbvr,vbvr-bench,checkpoints,eval}`; repo `Kkuntal990/think-gen` @ `96d2cf3`; manifests `k8s/job-wan-1p3b-smoke.yaml`, `k8s/job-vbvr-eval.yaml`, `k8s/job-wan-ti2v-5b-baseline.yaml`.
- **Result:** worked — full pipeline proven. Not yet done: full 500-sample **base** VBVR-Bench number (subset only so far), and the actual TI2V-5B fine-tune (Phase 4) + its eval (Phase 5).

<!-- next: record Phase 4 results (loss/VRAM/throughput + checkpoints) and the native-res base mean_score, then Phase 5 eval of the fine-tuned ckpt vs base -->

