#!/usr/bin/env python
"""Attentive fine-grained readout probe over IMAGE-region tokens (THROWAWAY).

Motivation (2026-07-28, literature-driven). The fine-grained-readout survey found
that our prior NO_SIGNAL is exactly what a *pooled text-token* probe would produce
even if signal exists:
  * spatial/object detail lives in the IMAGE-region hidden states at MID layers and
    only a lossy, late copy reaches the think/answer tokens (2410.07149, 2506.04706);
  * mean/last pooling is an information bottleneck — attentive probing (a learned
    query cross-attending over ALL tokens) is the corrected protocol V-JEPA itself
    adopted (2506.10178, 2404.08471);
  * massive-activation dims + attention-sink tokens dominate cosine unless stripped
    (2402.17762, 2503.03321) — the same phenomenon our feature_mean fights.

So the prior probe (pooled reasoning span -> global CLS) was doubly mismatched: wrong
tokens (reasoning, not image), wrong reduction (mean, not attentive). This probe fixes
both on the caches we ALREADY have — no re-extraction:
  features  = IMAGE-region hidden states, MID tap layers, binned to S order-preserving
              slots (data_io sequential pooling; a bounded stand-in for per-token
              attention), train-fold feature_mean subtracted (kills massive-activation
              dims / neutralises sinks).
  readout   = a learned-query cross-attention head over the S image slots.
  baseline  = ridge(first_dino + first_siglip + prompt) -> target (what WAN already has).

Three readouts per cell, so the DELTAS localise the bottleneck:
  base_cos     ridge(first+prompt) -> target                         (the baseline)
  imgmean_cos  ridge(mean-pooled image slots) -> target             (pooled image)
  imgattn_cos  attentive(image slots) -> target                     (attentive image)
  => imgattn - base    : does attentive image-token readout ADD signal?
  => imgattn - imgmean : was POOLING the bottleneck (agent's hypothesis)?

Primary target = delta_dino (final-first DINOv2-CLS): the reframe showed it has real
headroom (base_cos ~0.63), unlike the near-saturated absolute frame.

*** DECISIVE CEILING CONTROL ***  On the observed_motion / diff_ceiling caches the
IMAGE-region tokens literally CONTAIN the final frame's own VLM encoding. If the
attentive image-token readout cannot decode the delta even THERE (imgattn - base ~ 0),
the wall is the readout / the Qwen->DINOv2 cross-space, not the source — and no
prompt/feature change on frozen states will help. If it CAN there but not on the
single-frame DELTA cache, the deficit is observation (=> goal-image / trained predictor).

Run once per (out-dir, cache-root) pair; the driver loops over the caches.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

# run_all + data_io live in the sibling decodability_probe dir.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROBE = os.path.join(os.path.dirname(_HERE), "decodability_probe")
sys.path.insert(0, _PROBE)
import data_io  # noqa: E402
import run_all  # noqa: E402

COS_EPS = 0.02
N_SHUFFLE = 12
SEED = 0
S_SLOTS = 64  # image tokens binned into this many order-preserving slots
N_QUERIES = 8  # learned cross-attention queries
PATCH_PCA = 128
# MID tap indices into the 8-tap array [0,5,10,15,21,26,31,36] -> taps 15/21/26,
# where spatial detail peaks (agent: ~1/3-2/3 depth, decays at the final layers).
DEFAULT_MID_TAPS = (3, 4, 5)
PRIMARY_TARGET = "delta_dino"


# --------------------------------------------------------------------------- #
# feature loading: IMAGE-region tokens -> [N, S, L*d]
# --------------------------------------------------------------------------- #
def _load_image_memory(clips, layers, n_slots):
    """Stream each cache once -> stacked image-token slot memory [N, S, L*d] + keep mask."""
    mem, keep = [], np.ones(len(clips), dtype=bool)
    t0 = time.time()
    for i, clip in enumerate(clips):
        try:
            m = data_io.load_reasoning(
                clip,
                mode="sequential",
                n_slots=n_slots,
                layers=layers,
                regions=(data_io.REGION_IMAGE,),
                stage="all",
                layer_concat=True,
            )  # -> [S, L*d]
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"[attn] image load failed {clip.clip_id}: {exc}")
            keep[i] = False
            continue
        mem.append(m.astype(np.float32))
        if (i + 1) % 50 == 0:
            print(f"[attn] image mem {i + 1}/{len(clips)} ({time.time() - t0:.0f}s)", flush=True)
    if not mem:
        raise SystemExit(
            "[attn] no image-region features could be loaded (check region tags / cache-root)"
        )
    return np.stack(mem).astype(np.float32), keep


def _aligned(out_dir, gt_base, cache_root, layers, n_slots):
    """Row-align image memory (live cache load) with cached targets/baselines by clip_id."""
    T = np.load(os.path.join(out_dir, "targets.npz"), allow_pickle=True)
    B = np.load(os.path.join(out_dir, "baseline_inputs.npz"), allow_pickle=True)
    t_ids = [str(x) for x in T["clip_ids"]]
    if [str(x) for x in B["clip_ids"]] != t_ids:
        raise SystemExit("targets/baseline clip order mismatch")
    t_index = {c: i for i, c in enumerate(t_ids)}

    clips = data_io.list_clips(gt_base, cache_root, require_cache=True)
    clips = [c for c in clips if c.clip_id in t_index]  # only clips with a cached target
    if not clips:
        raise SystemExit(f"[attn] no clips under {cache_root} intersect targets in {out_dir}")

    mem_full, keep = _load_image_memory(clips, layers, n_slots)
    kept_clips = [c for c, k in zip(clips, keep) if k]
    common = [c.clip_id for c in kept_clips]
    trow = [t_index[cid] for cid in common]

    first = np.hstack(
        [np.asarray(B["first_dino_cls"])[trow], np.asarray(B["first_siglip"])[trow]]
    ).astype(np.float32)
    prompt = np.asarray(B["prompt_siglip"])[trow].astype(np.float32)
    first_dino = np.asarray(B["first_dino_cls"])[trow].astype(np.float32)
    final_dino = np.asarray(T["final_dino_cls"])[trow].astype(np.float32)
    final_sig = np.asarray(T["final_siglip"])[trow].astype(np.float32)
    first_sig = np.asarray(B["first_siglip"])[trow].astype(np.float32)
    final_patch = (
        np.asarray(T["final_dino_patch"])[trow].astype(np.float32)
        if "final_dino_patch" in T.files
        else None
    )

    targets = {
        "delta_dino": (final_dino - first_dino).astype(np.float32),
        "abs_dino": final_dino,
        "delta_siglip": (final_sig - first_sig).astype(np.float32),
    }
    return (
        common,
        mem_full.astype(np.float32),
        first,
        prompt,
        targets,
        final_patch,
        (first_dino, final_dino),
    )


# --------------------------------------------------------------------------- #
# attentive readout head (learned queries cross-attend over image slots)
# --------------------------------------------------------------------------- #
def _attn_cv(mem, Y, folds, device, seed=SEED):
    """Per-fold learned-query cross-attention over image slots -> target; returns raw-unit preds.

    Train-only standardisation: the feature_mean (massive-activation removal) and the
    per-dim scale are fit on the TRAIN slots only, and the target scaler on train rows
    only -> no leakage. Mirrors run_all._seq_head_cv but predicts one target vector.
    """
    import torch
    import torch.nn as nn

    N, S, F = mem.shape
    dout = Y.shape[1]
    dev = torch.device(device)
    pred = np.zeros_like(Y, dtype=np.float64)

    class AttnHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(F, 256)
            self.pos = nn.Parameter(torch.randn(S, 256) * 0.02)
            self.q = nn.Parameter(torch.randn(N_QUERIES, 256) * 0.02)
            self.attn = nn.MultiheadAttention(256, 4, batch_first=True, dropout=0.1)
            self.norm = nn.LayerNorm(256)
            self.out = nn.Sequential(
                nn.Linear(N_QUERIES * 256, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, dout)
            )

        def forward(self, x):
            h = self.in_proj(x) + self.pos.unsqueeze(0)[:, : x.shape[1], :]
            q = self.q.unsqueeze(0).expand(x.shape[0], -1, -1)
            a, _ = self.attn(q, h, h)  # [B, Nq, 256]
            return self.out(self.norm(a).reshape(x.shape[0], -1))

    for tr, te in folds:
        torch.manual_seed(seed)
        s_mean = mem[tr].reshape(-1, F).mean(0)  # train-only feature_mean (kills massive dims)
        s_std = mem[tr].reshape(-1, F).std(0) + 1e-6
        y_mean = Y[tr].mean(0)
        y_std = Y[tr].std(0) + 1e-6

        Xtr = torch.tensor((mem[tr] - s_mean) / s_std, dtype=torch.float32, device=dev)
        Ytr = torch.tensor((Y[tr] - y_mean) / y_std, dtype=torch.float32, device=dev)
        Xte = torch.tensor((mem[te] - s_mean) / s_std, dtype=torch.float32, device=dev)

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tr))
        nval = max(6, int(round(0.15 * len(tr))))
        nval = min(nval, len(tr) - 1)
        vi = torch.tensor(perm[:nval], device=dev)
        ii = torch.tensor(perm[nval:], device=dev)

        net = AttnHead().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.MSELoss()
        best_val, best_state, bad = float("inf"), None, 0
        for _ in range(300):
            net.train()
            opt.zero_grad()
            lossf(net(Xtr[ii]), Ytr[ii]).backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                vloss = float(lossf(net(Xtr[vi]), Ytr[vi]).item())
            if vloss < best_val - 1e-5:
                best_val, best_state, bad = (
                    vloss,
                    {k: v.detach().clone() for k, v in net.state_dict().items()},
                    0,
                )
            else:
                bad += 1
                if bad >= 30:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            p = net(Xte).cpu().numpy()
        pred[te] = p * y_std + y_mean
    return pred


def _ridge_cos(X, Y, folds):
    return float(run_all._cos_rows(run_all._run_cv(X, Y, folds, "ridge", "cpu"), Y).mean())


def _attn_cos(mem, Y, folds, device):
    return float(run_all._cos_rows(_attn_cv(mem, Y, folds, device), Y).mean())


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="attentive fine-grained readout probe (throwaway)")
    ap.add_argument("--out-dir", required=True, help="dir with targets.npz/baseline_inputs.npz")
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", required=True, help="cache tree with IMAGE-region tokens")
    ap.add_argument("--label", default="")
    ap.add_argument("--slots", type=int, default=S_SLOTS)
    ap.add_argument(
        "--mid-taps",
        default=",".join(str(x) for x in DEFAULT_MID_TAPS),
        help="comma-sep tap indices into the 8-tap array (default mid layers 3,4,5)",
    )
    args = ap.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    label = args.label or os.path.basename(args.out_dir.rstrip("/"))
    layers = [int(x) for x in args.mid_taps.split(",") if x != ""]
    print(
        f"[attn] {label} device={device} cache={args.cache_root} "
        f"slots={args.slots} mid_taps={layers}",
        flush=True,
    )

    clip_ids, mem, first, prompt, targets, final_patch, (fd, nd) = _aligned(
        args.out_dir, args.gt_base, args.cache_root, layers, args.slots
    )
    N, S, F = mem.shape
    splits = np.array([c.split("/")[0] for c in clip_ids])
    tasks = np.array(["/".join(c.split("/")[:2]) for c in clip_ids])
    idxs = np.array([c.split("/")[-1] for c in clip_ids])
    cos_ff = float((run_all._unit(fd) * run_all._unit(nd)).sum(1).mean())
    print(f"[attn] {label} N={N} mem={mem.shape} cos(first,final)={cos_ff:.3f}", flush=True)

    base_in = np.hstack([first, prompt]).astype(np.float32)
    mem_mean = mem.mean(axis=1).astype(np.float32)  # pooled image slots -> [N, F]

    rng = np.random.default_rng(SEED)
    rows = []
    for ds in sorted(np.unique(splits).tolist()):
        srows = np.where(splits == ds)[0]
        s_fam, s_idx = tasks[srows], idxs[srows]
        # fine-grained patch target: per-split unsupervised PCA of the patch grid
        patch_target = None
        if final_patch is not None:
            pf = final_patch[srows].reshape(len(srows), -1)
            try:
                from sklearn.decomposition import PCA

                nc = int(min(PATCH_PCA, len(srows) - 1, pf.shape[1]))
                patch_target = PCA(
                    n_components=nc, svd_solver="randomized", random_state=SEED
                ).fit_transform(pf)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"[attn] patch PCA failed {ds}: {exc}")
        for cv in ("within_family", "cross_family"):
            folds = (
                run_all._within_family_folds(s_fam, s_idx)
                if cv == "within_family"
                else run_all._group_kfold_folds(s_fam)
            )
            cell_targets = dict(targets)
            if patch_target is not None:
                cell_targets = {**targets, "abs_dino_patch": patch_target}
            for tname, Yall in cell_targets.items():
                Y = Yall[srows] if tname != "abs_dino_patch" else Yall
                base_cos = _ridge_cos(base_in[srows], Y, folds)
                imgmean_cos = _ridge_cos(mem_mean[srows], Y, folds)
                imgattn_cos = _attn_cos(mem[srows], Y, folds, device)
                rec = {
                    "split": ds,
                    "cv": cv,
                    "target": tname,
                    "base_cos": base_cos,
                    "imgmean_cos": imgmean_cos,
                    "imgattn_cos": imgattn_cos,
                    "attn_minus_base": imgattn_cos - base_cos,
                    "attn_minus_mean": imgattn_cos - imgmean_cos,
                    "mean_minus_base": imgmean_cos - base_cos,
                }
                if tname == PRIMARY_TARGET:
                    nulls = []
                    for _ in range(N_SHUFFLE):
                        p = rng.permutation(len(Y))
                        nulls.append(
                            _attn_cos(mem[srows], Y[p], folds, device)
                            - _ridge_cos(base_in[srows], Y[p], folds)
                        )
                    rec["shuffle_p95"] = float(np.percentile(nulls, 95))
                    rec["beats_null"] = bool((imgattn_cos - base_cos) > np.percentile(nulls, 95))
                rows.append(rec)
                ab, am = imgattn_cos - base_cos, imgattn_cos - imgmean_cos
                nul = f" [beats_null={rec.get('beats_null')}]" if "beats_null" in rec else ""
                print(
                    f"[attn] {ds:16s} {cv:13s} {tname:16s} base={base_cos:.3f} "
                    f"imgmean={imgmean_cos:.3f} imgattn={imgattn_cos:.3f} "
                    f"(attn-base={ab:+.4f} attn-mean={am:+.4f}){nul}",
                    flush=True,
                )

    out = {
        "label": label,
        "n_clips": N,
        "slots": S,
        "mid_taps": layers,
        "feature_dim": F,
        "cos_first_final": cos_ff,
        "primary_target": PRIMARY_TARGET,
        "cos_eps": COS_EPS,
        "rows": rows,
    }
    with open(os.path.join(args.out_dir, "attn_readout_results.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\n===== ATTN READOUT SUMMARY [{label}] =====", flush=True)
    print(f"cos(first,final)={cos_ff:.3f}  N={N}  mem={mem.shape}", flush=True)
    for r in rows:
        star = " *primary" if r["target"] == PRIMARY_TARGET else ""
        nul = f" beats_null={r['beats_null']}" if "beats_null" in r else ""
        print(
            f"  {r['target']:16s} {r['cv']:13s} base={r['base_cos']:.3f} "
            f"attn={r['imgattn_cos']:.3f} attn-base={r['attn_minus_base']:+.4f} "
            f"attn-mean={r['attn_minus_mean']:+.4f}{nul}{star}",
            flush=True,
        )
    print(f"[attn] wrote {args.out_dir}/attn_readout_results.json", flush=True)


if __name__ == "__main__":
    main()
