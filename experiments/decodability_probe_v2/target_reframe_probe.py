#!/usr/bin/env python
"""Target-reframe decodability probe (THROWAWAY).

Motivation (2026-07-28): the standard probe targets the ABSOLUTE final-frame
embedding, which first-frame+prompt already predicts at cos ~0.936 — a
near-saturated target with almost no incremental headroom. The observed-motion
CEILING (VLM sees the GT video) also added ~0, proving the *target*, not just the
source, was the bottleneck. This probe re-points at what the first frame CANNOT
give: the CHANGE.

Reframed targets (all computed from ALREADY-CACHED npz — no re-encode):
  * delta_dino   = final_dino_cls  - first_dino_cls
  * delta_siglip = final_siglip    - first_siglip
  * abs_dino     = final_dino_cls              (regression anchor: reproduces the
                                                near-saturated absolute result)

For each (target x reasoning-variant x probe x CV x split) it reports the
INCREMENTAL Δcos over first+prompt, plus the baseline cos on the reframed target
(to expose the headroom) and a label-shuffle null on the pre-registered primary
(delta_dino x reasoning_answer). Reuses run_all's proven per-fold CV (train-only
StandardScaler -> no leakage) + _ridge_probe/_mlp_probe/_cos_rows/_metrics.

Run once per out-dir; the driver loops over endstate/vlwm/observed_motion/planning.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

# run_all lives in the sibling decodability_probe dir.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "decodability_probe"))
import run_all  # noqa: E402

COS_EPS = 0.02
N_SHUFFLE = 12
SEED = 0
VARIANTS = ("reasoning", "reasoning_think", "reasoning_answer")
PRIMARY_VARIANT = "reasoning_answer"
PRIMARY_TARGET = "delta_dino"


def _aligned(out_dir: str):
    """Load + row-align reasoning features (features_v2.npz) with targets/baselines by clip_id."""
    T = np.load(os.path.join(out_dir, "targets.npz"), allow_pickle=True)
    B = np.load(os.path.join(out_dir, "baseline_inputs.npz"), allow_pickle=True)
    F = np.load(os.path.join(out_dir, "features_v2.npz"), allow_pickle=True)

    t_ids = [str(x) for x in T["clip_ids"]]
    b_ids = [str(x) for x in B["clip_ids"]]
    if t_ids != b_ids:
        raise SystemExit("targets/baseline clip order mismatch")
    f_ids_full = [str(x) for x in F["clip_ids"]]
    keep = np.asarray(F["keep"], bool) if "keep" in F.files else np.ones(len(f_ids_full), bool)
    kept_ids = [c for c, k in zip(f_ids_full, keep) if k]  # order of the reasoning_* rows

    t_index = {c: i for i, c in enumerate(t_ids)}
    k_index = {c: i for i, c in enumerate(kept_ids)}
    common = [c for c in kept_ids if c in t_index]  # keep feature order
    frow = [k_index[c] for c in common]
    trow = [t_index[c] for c in common]

    feats = {v: np.asarray(F[f"{v}_global"])[frow].astype(np.float32) for v in VARIANTS}
    first_dino = np.asarray(B["first_dino_cls"])[trow].astype(np.float32)
    first_sig = np.asarray(B["first_siglip"])[trow].astype(np.float32)
    final_dino = np.asarray(T["final_dino_cls"])[trow].astype(np.float32)
    final_sig = np.asarray(T["final_siglip"])[trow].astype(np.float32)

    first = np.hstack([first_dino, first_sig]).astype(np.float32)
    prompt = np.asarray(B["prompt_siglip"])[trow].astype(np.float32)
    targets = {
        "abs_dino": final_dino,
        "delta_dino": (final_dino - first_dino).astype(np.float32),
        "delta_siglip": (final_sig - first_sig).astype(np.float32),
    }
    return common, feats, first, prompt, targets, (first_dino, final_dino)


def _incremental(Rmat, first, prompt, Y, folds, probe, device):
    base = np.hstack([first, prompt]).astype(np.float32)
    full = np.hstack([Rmat, first, prompt]).astype(np.float32)
    pf = np.zeros_like(Y, dtype=np.float64)
    pb = np.zeros_like(Y, dtype=np.float64)
    for tr, te in folds:
        if probe == "ridge":
            pf[te] = run_all._ridge_probe(full[tr], Y[tr], full[te])
            pb[te] = run_all._ridge_probe(base[tr], Y[tr], base[te])
        else:
            pf[te] = run_all._mlp_probe(full[tr], Y[tr], full[te], device)
            pb[te] = run_all._mlp_probe(base[tr], Y[tr], base[te], device)
    fc = float(run_all._cos_rows(pf, Y).mean())
    bc = float(run_all._cos_rows(pb, Y).mean())
    return fc - bc, fc, bc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    label = args.label or os.path.basename(args.out_dir.rstrip("/"))
    print(f"[reframe] {label} device={device} out_dir={args.out_dir}", flush=True)

    clip_ids, feats, first, prompt, targets, (fd, nd) = _aligned(args.out_dir)
    N = len(clip_ids)
    splits = np.array([c.split("/")[0] for c in clip_ids])
    tasks = np.array(["/".join(c.split("/")[:2]) for c in clip_ids])
    idxs = np.array([c.split("/")[-1] for c in clip_ids])

    # characterize how first-frame-dominated the ABSOLUTE target is
    cos_ff = float((run_all._unit(fd) * run_all._unit(nd)).sum(1).mean())
    rel_change = float((np.linalg.norm(nd - fd, axis=1) / (np.linalg.norm(nd, axis=1) + 1e-8)).mean())
    print(f"[reframe] {label} N={N} cos(first,final)={cos_ff:.3f} mean||final-first||/||final||={rel_change:.3f}", flush=True)

    rng = np.random.default_rng(SEED)
    rows = []
    for ds in sorted(np.unique(splits).tolist()):
        srows = np.where(splits == ds)[0]
        s_fam, s_idx = tasks[srows], idxs[srows]
        for cv in ("within_family", "cross_family"):
            folds = (run_all._within_family_folds(s_fam, s_idx) if cv == "within_family"
                     else run_all._group_kfold_folds(s_fam))
            for tname, Yall in targets.items():
                Y = Yall[srows]
                for probe in ("ridge", "mlp"):
                    for v in VARIANTS:
                        dcos, full_cos, base_cos = _incremental(feats[v][srows], first[srows], prompt[srows], Y, folds, probe, device)
                        rec = {"split": ds, "cv": cv, "target": tname, "probe": probe, "variant": v,
                               "delta_cos": dcos, "full_cos": full_cos, "base_cos": base_cos}
                        # label-shuffle null on the pre-registered primary cell
                        if tname == PRIMARY_TARGET and v == PRIMARY_VARIANT and probe == "ridge":
                            nulls = []
                            for _ in range(N_SHUFFLE):
                                p = rng.permutation(len(Y))
                                nd_, _, _ = _incremental(feats[v][srows], first[srows], prompt[srows], Y[p], folds, probe, device)
                                nulls.append(nd_)
                            rec["shuffle_p95"] = float(np.percentile(nulls, 95))
                            rec["beats_null"] = bool(dcos > np.percentile(nulls, 95))
                        rows.append(rec)

    out = {"label": label, "n_clips": N, "cos_first_final": cos_ff, "rel_change": rel_change,
           "primary_target": PRIMARY_TARGET, "primary_variant": PRIMARY_VARIANT, "cos_eps": COS_EPS, "rows": rows}
    with open(os.path.join(args.out_dir, "reframe_results.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)

    # compact stdout summary: primary cell + per-target baseline headroom
    print(f"\n===== REFRAME SUMMARY [{label}] =====", flush=True)
    print(f"absolute-target saturation: cos(first,final)={cos_ff:.3f}, rel change={rel_change:.3f}", flush=True)
    for tname in ("abs_dino", "delta_dino", "delta_siglip"):
        for cv in ("within_family", "cross_family"):
            rs = [r for r in rows if r["target"] == tname and r["cv"] == cv and r["probe"] == "ridge"]
            base = np.mean([r["base_cos"] for r in rs]) if rs else float("nan")
            line = f"  {tname:12s} {cv:13s} base_cos={base:.3f} | "
            line += " ".join(f"{r['variant'].replace('reasoning','R')}Δ={r['delta_cos']:+.4f}" for r in rs)
            prim = [r for r in rs if r["variant"] == PRIMARY_VARIANT and "beats_null" in r]
            if prim:
                line += f"  [primary beats_null={prim[0]['beats_null']} p95={prim[0]['shuffle_p95']:+.4f}]"
            print(line, flush=True)
    print(f"[reframe] wrote {args.out_dir}/reframe_results.json", flush=True)


if __name__ == "__main__":
    main()
