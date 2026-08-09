# Decodability probe (THROWAWAY)

A one-off, isolated diagnostic — **not** part of the training/eval pipeline (imports
nothing from `src/` or `scripts/`; re-implements the tiny cache-path/schema helpers
locally). It answers a single question before we invest in any conditioning
architecture: **does the frozen Qwen3-VL-8B reasoning cache contain a *decodable*
representation of the target video structure that is INCREMENTAL over the first
frame + prompt (what the WAN generator already has), and is that structure GLOBAL
or SEQUENTIAL/SPATIAL?** The decisive number is the incremental delta
`metric(reasoning + first + prompt) − metric(first + prompt)`; everything is
reported incremental-over-baseline so a probe that merely recovers first-frame
content (a return-to-origin family, say) can't masquerade as success.

## What it does

- **Targets** (frozen encoders): the **final frame** = the LAST decoded frame of
  `ground_truth.mp4` (there is no `final_frame.png` in the GT tree) → DINOv2 CLS
  (primary) + patch grid (spatial) + SigLIP image; a `[K=8, d]` DINOv2-CLS trajectory
  uniformly sampled from `ground_truth.mp4` (carries the signal for return-to-origin
  families). Any clip that fails to decode is warned about and skipped, keeping all
  arrays row-aligned.
- **Baseline inputs** (same encoders): `first_frame.png` → DINOv2 CLS + SigLIP;
  `prompt.txt` → SigLIP text.
- **Reasoning X** (streamed one `.pt` at a time): per-layer mean-pool → global
  `[8×4096]`; token-binned order-preserving slots `[32, 8×4096]` for the sequential head.
- **Probes**: Ridge (linear, α by GCV) and a small MLP (nonlinear), per-fold
  `StandardScaler` fit on train only (kills Qwen massive activations, no leakage).
- **Conditions**: mean (chance) · prompt · first · first+prompt (**baseline**) ·
  reasoning · reasoning+first+prompt (**incremental test**).
- **Splits**: within-family (leave-1-of-5-out) and cross-family (GroupKFold, the
  OOD-relevant test), run separately for In-Domain vs Out-of-Domain.
- **Controls**: matched-vs-mismatched within family (instance-specificity), and a
  global-vs-sequential trajectory head (sequential ≫ global-repeated ⇒ temporal).

## Run

```bash
# stage sources to the PVC (via think-gen-mon) + apply the A100 Job
experiments/decodability_probe/launch.sh                 # add --dry-run to validate only

kubectl -n svcl-self-improve logs -l task=decodability-probe -f --tail=40
kubectl -n svcl-self-improve exec think-gen-mon -- cat /outputs/analysis/decodability_probe/report.md
```

Outputs land in `/outputs/analysis/decodability_probe/`: `features.npz`, `targets.npz`,
`baseline_inputs.npz`, `results.json`, `report.md` (populated decision table). Re-runs
reuse existing `.npz` (`--force-encode` / `--force-features` to rebuild).

Local sanity (no cluster/heavy deps): `python -m py_compile run_all.py data_io.py
encode_targets.py`. Job = 1× `nvidia.com/a100` (`NVIDIA-A100-SXM4-80GB` via
nodeAffinity, no tolerations, priority-0), `/outputs` PVC, ~8 CPU / 48 Gi.

## Decision table it produces

| Outcome | Fires when | Implication |
|---|---|---|
| **NO_SIGNAL** | reasoning adds ~nothing over baseline (both CV schemes) | frozen reasoning lacks non-redundant solution structure → change cache extraction or abandon; **DO NOT build FiLM** |
| **SIGNAL_GLOBAL** | adds signal cross-family, captured by a pooled vector | FiLM / adaLN conditioning justified |
| **SIGNAL_SEQUENTIAL** | adds signal cross-family **and** sequential/spatial | cross-attention over reasoning tokens, **no pooling** |
| **WITHIN_ONLY** | decodable within-family but not cross-family | won't generalize (OOD) — conditioning unlikely to help VBVR-Bench OOD |
