#!/usr/bin/env python
"""Orchestrator for the VLM-reasoning-cache decodability probe (THROWAWAY).

Question
--------
Does the FROZEN Qwen3-VL-8B reasoning cache contain a *decodable* representation of
the TARGET video structure that is INCREMENTAL over the first-frame + prompt (the info
the WAN generator already has), and is that structure GLOBAL or SEQUENTIAL/SPATIAL?

The single decisive number is the INCREMENTAL delta:
    Delta = metric(reasoning + first + prompt)  -  metric(first + prompt)
A probe that merely recovers first-frame content is reading the INPUT, not the solution,
so every headline is reported as incremental-over-the-baseline.

Pipeline (this file only orchestrates; encoding + cache IO live in the sibling modules):
  1. data_io.list_clips           -> discover clips + match reasoning caches
  2. encode_targets.encode_all    -> targets.npz + baseline_inputs.npz (frozen DINOv2/SigLIP)
  3. data_io.load_reasoning       -> stream caches -> global [32768] + sequential [32,32768]
  4. probes (Ridge + MLP)         -> per (dataset-split x CV x target x condition)
  5. control (matched vs mismatched within family) + trajectory (global vs sequential)
  6. decision table -> results.json + report.md

Self-contained: imports NOTHING from src/ or scripts/ (only its two sibling modules).
Deps: numpy, scikit-learn, torch, transformers, pillow, imageio(+ffmpeg).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

import data_io
import encode_targets

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
N_SLOTS = 32                       # sequential reasoning slots (data_io default)
K_TRAJ = encode_targets.K_TRAJ     # trajectory frames (from encode_targets)
COS_EPS = 0.02                     # "meaningful" incremental cosine
TOP5_EPS = 0.03                    # "meaningful" incremental retrieval@5
SEQ_GAP_EPS = 0.03                 # sequential >> global-repeated threshold
SPATIAL_GAP_EPS = 0.02             # patch-incremental >> cls-incremental threshold
RP_DIM = 512                       # random projection dim for the sequential head input
PATCH_PCA = 128                    # unsupervised target-PCA dim for the spatial target
SEED = 0

# Input conditions, each a list of feature blocks to concatenate.
# The all-token "reasoning" block is KEPT (regression anchor vs the prior NO_SIGNAL
# run); the region-isolated "reasoning_think" / "reasoning_answer" blocks are added
# to remove the two confounds (image/instruction redundancy, wrong-span pooling).
CONDITIONS: dict[str, list[str]] = {
    "mean":                            [],                                  # chance floor
    "prompt":                          ["prompt"],
    "first":                           ["first"],
    "first+prompt":                    ["first", "prompt"],                 # THE baseline
    # all-token (confounded; kept for comparison / regression anchor)
    "reasoning":                       ["reasoning"],
    "reasoning+first+prompt":          ["reasoning", "first", "prompt"],
    # THINK-only (drops image/instruction re-encoding redundant with `first`)
    "reasoning_think":                 ["reasoning_think"],
    "reasoning_think+first+prompt":    ["reasoning_think", "first", "prompt"],
    # committed-answer tail only (post-gen THINK, last min(num_answer, n) tokens)
    "reasoning_answer":                ["reasoning_answer"],
    "reasoning_answer+first+prompt":   ["reasoning_answer", "first", "prompt"],
}
BASELINE_COND = "first+prompt"
FULL_COND = "reasoning+first+prompt"   # all-token full cond (matched/mismatched control)

# The reasoning variants under test. Each maps to its X-only and incremental
# (X+first+prompt vs first+prompt) conditions. The incremental Δ, the decision and
# the report all generalise over this dict instead of the single hard-coded pair.
REASONING_VARIANTS: dict[str, dict[str, str]] = {
    "reasoning":        {"only": "reasoning",        "full": "reasoning+first+prompt"},
    "reasoning_think":  {"only": "reasoning_think",  "full": "reasoning_think+first+prompt"},
    "reasoning_answer": {"only": "reasoning_answer", "full": "reasoning_answer+first+prompt"},
}
# Pre-registered PRIMARY: THINK-only is the cleanest de-redundant test (whole
# deliberation, no image/instruction overlap, least truncation), so the headline
# verdict is keyed on it to avoid max-picking across variants.
PRIMARY_VARIANT = "reasoning_think"
# Variants that get the (expensive) trajectory global-vs-sequential head.
TRAJ_VARIANTS = ("reasoning", "reasoning_think", "reasoning_answer")

# features cache schema — bumped so a stale prior features.npz (which lacks the
# region-isolated arrays) can never be silently reused (mirrors the CLAUDE.md
# "silently resumes" footgun discipline).
FEATURES_FILE = "features_v2.npz"
FEATURES_SCHEMA = 2
_FEATURE_DATA_KEYS = (
    "reasoning_global", "reasoning_think_global", "reasoning_answer_global",
    "reasoning_seq", "reasoning_think_seq", "reasoning_answer_seq",
    "num_answer_tokens", "n_think", "n_postgen_think", "n_answer",
    "answer_differs", "answer_truncated",
)
_FEATURE_REQUIRED_KEYS = ("clip_ids", "keep", "schema_version", "n_slots") + _FEATURE_DATA_KEYS

# targets -> which probes to run (Ridge always; MLP for the two global embeddings)
TARGET_PROBES = {
    "dino_cls":   ["ridge", "mlp"],   # primary global appearance of final frame
    "siglip":     ["ridge", "mlp"],   # secondary global (robustness across encoder)
    "dino_patch": ["ridge"],          # spatial (patch-grid, PCA-reduced)
}
PRIMARY_TARGET = "dino_cls"


# --------------------------------------------------------------------------- #
# small numeric helpers
# --------------------------------------------------------------------------- #
def _unit(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)


def _cos_rows(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return (_unit(pred) * _unit(true)).sum(axis=1)


def _metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """cosine (mean), R^2 (uniform), retrieval top-1/top-5 within the test set."""
    from sklearn.metrics import r2_score

    cos = float(_cos_rows(pred, true).mean())
    try:
        r2 = float(r2_score(true, pred, multioutput="uniform_average"))
    except Exception:  # noqa: BLE001
        r2 = float("nan")
    Pn, Tn = _unit(pred), _unit(true)
    sim = Pn @ Tn.T                                  # row i: pred_i vs every true_j
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    ranks = np.empty(n, dtype=int)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0])
    return {
        "cos": cos,
        "r2": r2,
        "top1": float((ranks == 0).mean()),
        "top5": float((ranks < 5).mean()),
        "chance_top1": 1.0 / n,
        "chance_top5": min(5.0, n) / n,
        "n": int(n),
    }


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #
def _ridge_probe(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Linear probe: per-fold standardize (train-only), RidgeCV (alpha by GCV)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    xs = StandardScaler().fit(Xtr)            # train-only mean/std -> kills massive activations
    ys = StandardScaler().fit(Ytr)
    Xtr2, Xte2 = xs.transform(Xtr), xs.transform(Xte)
    Ytr2 = ys.transform(Ytr)
    model = RidgeCV(alphas=np.logspace(-1.0, 5.0, 13))
    model.fit(Xtr2, Ytr2)
    return ys.inverse_transform(model.predict(Xte2))   # back to raw target units


def _mlp_probe(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, device: str, seed: int = SEED) -> np.ndarray:
    """Nonlinear probe: standardize (+PCA on wide X) -> 1-hidden-layer MLP, early-stop."""
    import torch
    import torch.nn as nn
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    xs = StandardScaler().fit(Xtr)
    Xtr2, Xte2 = xs.transform(Xtr), xs.transform(Xte)
    if Xtr2.shape[1] > 256:                    # reduce wide (reasoning) inputs -> regularize
        nc = int(min(256, Xtr2.shape[0] - 2))
        if nc >= 2:
            pca = PCA(n_components=nc, svd_solver="randomized", random_state=seed).fit(Xtr2)
            Xtr2, Xte2 = pca.transform(Xtr2), pca.transform(Xte2)
    ys = StandardScaler().fit(Ytr)
    Ytr2 = ys.transform(Ytr)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = Xtr2.shape[0]
    perm = rng.permutation(n)
    nval = max(8, int(round(0.15 * n)))
    nval = min(nval, n - 1)                     # keep >=1 train row on tiny folds (small --limit)
    vi, ti = perm[:nval], perm[nval:]

    dev = torch.device(device)
    Xt = torch.tensor(Xtr2, dtype=torch.float32, device=dev)
    Yt = torch.tensor(Ytr2, dtype=torch.float32, device=dev)
    din, dout = Xtr2.shape[1], Ytr2.shape[1]
    net = nn.Sequential(
        nn.Linear(din, 384), nn.ReLU(), nn.Dropout(0.4), nn.Linear(384, dout)
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()

    best_val, best_state, patience, bad = float("inf"), None, 20, 0
    for _ in range(150):
        net.train()
        opt.zero_grad()
        lossf(net(Xt[ti]), Yt[ti]).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            vloss = float(lossf(net(Xt[vi]), Yt[vi]).item())
        if vloss < best_val - 1e-5:
            best_val, best_state, bad = vloss, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred2 = net(torch.tensor(Xte2, dtype=torch.float32, device=dev)).cpu().numpy()
    return ys.inverse_transform(pred2)


def _run_cv(Xmat: np.ndarray, Y: np.ndarray, folds, probe: str, device: str) -> np.ndarray:
    """Predict every subset row exactly once via its held-out fold; returns raw-unit preds."""
    pred = np.zeros_like(Y, dtype=np.float64)
    for tr, te in folds:
        if Xmat.shape[1] == 0:                                  # mean-predictor floor
            pred[te] = np.repeat(Y[tr].mean(axis=0, keepdims=True), len(te), axis=0)
        elif probe == "ridge":
            pred[te] = _ridge_probe(Xmat[tr], Y[tr], Xmat[te])
        else:
            pred[te] = _mlp_probe(Xmat[tr], Y[tr], Xmat[te], device)
    return pred


# --------------------------------------------------------------------------- #
# cross-validation folds
# --------------------------------------------------------------------------- #
def _within_family_folds(families: np.ndarray, idxs: np.ndarray):
    """Leave-1-of-5-out: fold f holds out the f-th instance of every family (families seen in train)."""
    rank = np.full(len(families), -1, dtype=int)
    for fam in np.unique(families):
        rows = np.where(families == fam)[0]
        order = rows[np.argsort(idxs[rows])]          # stable by instance id
        for r, row in enumerate(order):
            rank[row] = r
    folds = []
    for f in range(int(rank.max()) + 1):
        te = np.where(rank == f)[0]
        if te.size == 0:
            continue
        tr = np.where(rank != f)[0]
        folds.append((tr, te))
    return folds


def _group_kfold_folds(families: np.ndarray, n_splits: int = 5):
    """Cross-family GroupKFold: hold out WHOLE families (the OOD-relevant test)."""
    from sklearn.model_selection import GroupKFold

    ng = len(np.unique(families))
    k = int(min(n_splits, ng))
    gkf = GroupKFold(n_splits=k)
    dummy = np.zeros(len(families))
    return list(gkf.split(dummy, groups=families))


# --------------------------------------------------------------------------- #
# feature loading (streaming) + persistence
# --------------------------------------------------------------------------- #
def _build_reasoning_features(clip_ids, id2clip, out_dir: Path, force: bool):
    """Stream caches ONCE per clip -> all region-isolated reasoning views, aligned to clip_ids.

    Each cache is read a single time (IO is the only real cost) and sliced into the
    all-token / THINK-only / answer-tail global ([N,32768] fp32) and sequential
    ([N,S,32768] fp16) arrays plus per-clip answer meta. Any clip whose cache fails
    to load (or lacks THINK / post-gen / num_answer_tokens) is dropped from ALL
    variants at once; the returned keep-mask lets the caller drop the matching rows
    from targets/baselines so every array stays row-aligned.

    Returns ``(feat_dict, keep)`` where ``feat_dict`` has the keys in
    ``_FEATURE_DATA_KEYS``. On the reuse path the arrays are already reduced to the
    kept ids (saved that way); on rebuild they contain only the kept clips.
    """
    fpath = out_dir / FEATURES_FILE
    if fpath.is_file() and not force:
        z = np.load(fpath, allow_pickle=True)
        have = set(z.files)
        # clip_ids is saved in FULL discovery order (with a companion `keep` mask), so a
        # run where some clips were dropped during the original build still matches here
        # and reuses the cache -- the prior version saved only the kept subset, which made
        # the guard fail (and rebuild ~500 caches) on every subsequent run after any drop.
        keys_ok = set(_FEATURE_REQUIRED_KEYS) <= have
        ids_ok = "clip_ids" in have and [str(x) for x in z["clip_ids"]] == list(clip_ids)
        schema_ok = "schema_version" in have and int(z["schema_version"]) == FEATURES_SCHEMA
        slots_ok = "n_slots" in have and int(z["n_slots"]) == N_SLOTS
        if keys_ok and ids_ok and schema_ok and slots_ok:
            print(f"[run_all] reusing {fpath}", flush=True)
            keep = np.asarray(z["keep"], dtype=bool)
            return {k: z[k] for k in _FEATURE_DATA_KEYS}, keep
        why = ("missing keys" if not keys_ok else "clip order" if not ids_ok
               else "schema" if not schema_ok else "n_slots")
        print(f"[run_all] {fpath.name} stale/incomplete ({why}) -> rebuilding", flush=True)

    acc: dict[str, list] = {k: [] for k in _FEATURE_DATA_KEYS}
    keep = np.ones(len(clip_ids), dtype=bool)
    t0 = time.time()
    for i, cid in enumerate(clip_ids):
        clip = id2clip[cid]
        try:
            v = data_io.load_reasoning_variants(clip, n_slots=N_SLOTS)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"[run_all] reasoning load failed {cid}: {exc}")
            keep[i] = False
            continue
        acc["reasoning_global"].append(v["reasoning_global"].astype(np.float32))
        acc["reasoning_think_global"].append(v["reasoning_think_global"].astype(np.float32))
        acc["reasoning_answer_global"].append(v["reasoning_answer_global"].astype(np.float32))
        acc["reasoning_seq"].append(v["reasoning_seq"].astype(np.float16))
        acc["reasoning_think_seq"].append(v["reasoning_think_seq"].astype(np.float16))
        acc["reasoning_answer_seq"].append(v["reasoning_answer_seq"].astype(np.float16))
        acc["num_answer_tokens"].append(int(v["num_answer_tokens"]))
        acc["n_think"].append(int(v["n_think"]))
        acc["n_postgen_think"].append(int(v["n_postgen_think"]))
        acc["n_answer"].append(int(v["n_answer"]))
        acc["answer_differs"].append(bool(v["answer_differs"]))
        acc["answer_truncated"].append(bool(v["answer_truncated"]))
        if (i + 1) % 50 == 0:
            print(f"[run_all] reasoning {i + 1}/{len(clip_ids)} ({time.time() - t0:.0f}s)", flush=True)

    if not acc["reasoning_global"]:
        raise SystemExit(
            f"[run_all] all {len(clip_ids)} reasoning caches failed to load "
            f"(dropped={int((~keep).sum())}); nothing to build -- check --cache-root / v2 schema"
        )

    feat = {
        "reasoning_global": np.stack(acc["reasoning_global"]).astype(np.float32),
        "reasoning_think_global": np.stack(acc["reasoning_think_global"]).astype(np.float32),
        "reasoning_answer_global": np.stack(acc["reasoning_answer_global"]).astype(np.float32),
        "reasoning_seq": np.stack(acc["reasoning_seq"]).astype(np.float16),
        "reasoning_think_seq": np.stack(acc["reasoning_think_seq"]).astype(np.float16),
        "reasoning_answer_seq": np.stack(acc["reasoning_answer_seq"]).astype(np.float16),
        "num_answer_tokens": np.asarray(acc["num_answer_tokens"], dtype=np.int64),
        "n_think": np.asarray(acc["n_think"], dtype=np.int64),
        "n_postgen_think": np.asarray(acc["n_postgen_think"], dtype=np.int64),
        "n_answer": np.asarray(acc["n_answer"], dtype=np.int64),
        "answer_differs": np.asarray(acc["answer_differs"], dtype=bool),
        "answer_truncated": np.asarray(acc["answer_truncated"], dtype=bool),
    }
    np.savez_compressed(
        fpath,
        # FULL discovery order + companion keep-mask so reuse matches even after drops.
        clip_ids=np.array(list(clip_ids)),  # plain '<U' string dtype (no object-pickle in npz)
        keep=np.asarray(keep, dtype=bool),  # boolean [n_full]; feat arrays are the kept subset
        schema_version=np.int64(FEATURES_SCHEMA),
        n_slots=np.int64(N_SLOTS),          # invalidate reuse if the slot count changes
        **feat,
    )
    print(f"[run_all] wrote {fpath}  reasoning={feat['reasoning_global'].shape} "
          f"think={feat['reasoning_think_global'].shape} "
          f"answer={feat['reasoning_answer_global'].shape}", flush=True)
    return feat, keep


# --------------------------------------------------------------------------- #
# trajectory: global-vs-sequential
# --------------------------------------------------------------------------- #
def _seq_head_cv(seq_rp: np.ndarray, traj: np.ndarray, folds, device: str):
    """Tiny attention head: reasoning slots -> per-frame trajectory [K,d]; per-frame cosine.

    A learned per-slot positional embedding is ADDED to the memory tokens: without
    it the query cross-attention (softmax over the slot set) is permutation-invariant
    over slots, so slot ORDER is provably unusable and the head can never detect
    sequential structure. With it, order CAN be used; whether it IS used is tested
    separately by the token-order-shuffle ablation in the trajectory driver.
    """
    import torch
    import torch.nn as nn

    n, S, din = seq_rp.shape
    K, dout = traj.shape[1], traj.shape[2]
    dev = torch.device(device)
    pred = np.zeros((n, K, dout), dtype=np.float64)

    class SeqHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(din, 256)
            self.pos = nn.Parameter(torch.randn(S, 256) * 0.02)  # per-slot position
            self.q = nn.Parameter(torch.randn(K, 256) * 0.02)
            self.attn = nn.MultiheadAttention(256, 4, batch_first=True, dropout=0.1)
            self.norm = nn.LayerNorm(256)
            self.out = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, dout))

        def forward(self, x):
            h = self.in_proj(x) + self.pos.unsqueeze(0)[:, : x.shape[1], :]
            q = self.q.unsqueeze(0).expand(x.shape[0], -1, -1)
            a, _ = self.attn(q, h, h)
            return self.out(self.norm(a))

    for tr, te in folds:
        torch.manual_seed(SEED)
        s_mean = seq_rp[tr].reshape(-1, din).mean(0)
        s_std = seq_rp[tr].reshape(-1, din).std(0) + 1e-6
        y_mean = traj[tr].reshape(-1, dout).mean(0)
        y_std = traj[tr].reshape(-1, dout).std(0) + 1e-6

        Xtr = torch.tensor(((seq_rp[tr] - s_mean) / s_std), dtype=torch.float32, device=dev)
        Ytr = torch.tensor(((traj[tr] - y_mean) / y_std), dtype=torch.float32, device=dev)
        Xte = torch.tensor(((seq_rp[te] - s_mean) / s_std), dtype=torch.float32, device=dev)

        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(tr))
        nval = max(6, int(round(0.15 * len(tr))))
        nval = min(nval, len(tr) - 1)          # keep >=1 train row on tiny folds (small --limit)
        vi = torch.tensor(perm[:nval], device=dev)
        ii = torch.tensor(perm[nval:], device=dev)

        net = SeqHead().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.MSELoss()
        best_val, best_state, bad = float("inf"), None, 0
        for _ in range(200):
            net.train()
            opt.zero_grad()
            lossf(net(Xtr[ii]), Ytr[ii]).backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                vloss = float(lossf(net(Xtr[vi]), Ytr[vi]).item())
            if vloss < best_val - 1e-5:
                best_val, best_state, bad = vloss, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 25:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            p = net(Xte).cpu().numpy()
        pred[te] = p * y_std + y_mean

    perframe = np.array([float(_cos_rows(pred[:, k], traj[:, k]).mean()) for k in range(K)])
    return perframe


def _ridge_repeated_cv(Xmat, traj_mean, traj, folds):
    """Ridge maps X -> mean-over-K target, then that single vector is compared per-frame."""
    pred = _run_cv(Xmat, traj_mean, folds, "ridge", "cpu")   # [n,d]
    K = traj.shape[1]
    return np.array([float(_cos_rows(pred, traj[:, k]).mean()) for k in range(K)])


def _shuffle_slots(seq_rp: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Independently permute the slot (S) axis of EACH clip -> destroys order.

    Feeding the SAME attention head both ordered and slot-shuffled inputs isolates
    order-sensitivity from estimator class (the estimator-matched control the review
    asks for): if per-frame cosine is unchanged by shuffling, the head is not using
    slot ORDER, so the structure it captures is not sequential. A per-clip (not
    global) permutation prevents a learned positional embedding from relabelling.
    """
    rng = np.random.default_rng(seed)
    out = np.empty_like(seq_rp)
    S = seq_rp.shape[1]
    for i in range(seq_rp.shape[0]):
        out[i] = seq_rp[i, rng.permutation(S)]
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="VLM reasoning-cache decodability probe (throwaway)")
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", default=data_io.DEFAULT_CACHE_ROOT)
    ap.add_argument("--out-dir", default=data_io.DEFAULT_OUT_DIR)
    ap.add_argument("--limit", type=int, default=0, help="cap #clips (0=all) for a quick test")
    ap.add_argument("--batch-size", type=int, default=16, help="encode batch size")
    ap.add_argument("--force-encode", action="store_true", help="re-encode even if npz exist")
    ap.add_argument("--force-features", action="store_true", help="rebuild features.npz")
    ap.add_argument("--skip-traj", action="store_true", help="skip the global-vs-sequential head")
    ap.add_argument(
        "--primary-variant", default=None, choices=sorted(REASONING_VARIANTS),
        help="override the pre-registered PRIMARY reasoning variant the headline verdict, "
             "label-shuffle null and MLP-selectivity check are keyed on. For the v2 "
             "ENDSTATE/VLWM approaches this MUST be 'reasoning_answer' (the committed "
             "answer span is the whole hypothesis) — v1 defaults to 'reasoning_think'.",
    )
    args = ap.parse_args()

    # Pre-registered primary is a module-level constant; the flag reassigns it BEFORE any
    # verdict/report code reads it (every reader is nested in main() or is data-driven off
    # results['decision']['primary_variant']), so the override propagates everywhere.
    global PRIMARY_VARIANT
    if args.primary_variant:
        PRIMARY_VARIANT = args.primary_variant
        print(f"[run_all] PRIMARY_VARIANT overridden -> {PRIMARY_VARIANT}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch  # local: keep module import-light
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[run_all] device={device}  out_dir={out_dir}", flush=True)

    # ---- 1. discover clips -------------------------------------------------- #
    clips = data_io.list_clips(args.gt_base, args.cache_root, require_cache=True)
    if args.limit:
        clips = clips[: args.limit]
    if not clips:
        raise SystemExit(f"[run_all] no clips found under {args.gt_base} with caches under {args.cache_root}")
    id2clip = {c.clip_id: c for c in clips}
    dims = data_io.infer_dims(clips)
    print(f"[run_all] {len(clips)} clips; inferred dims={dims}", flush=True)

    # Region-isolation (THINK-only) and answer-tail (post-gen THINK) both require the
    # v2 per-token tags. Fail loud rather than silently degrade reasoning_think ->
    # reasoning (region no-op) or reasoning_answer -> all-THINK-tail incl. prefill stub.
    if not dims.get("has_region", False):
        raise SystemExit("[run_all] caches lack token_region; cannot isolate THINK/answer (need v2 caches)")
    if not dims.get("has_stage", False):
        raise SystemExit("[run_all] caches lack stage_mask; cannot isolate the post-gen answer tail (need v2 caches)")
    if not dims.get("has_num_answer", False):
        raise SystemExit("[run_all] caches lack num_answer_tokens; cannot isolate the committed-answer tail "
                         "(need v2 caches). Without it every clip would raise inside load_reasoning_variants "
                         "and be dropped from ALL variants, silently shrinking N and breaking the "
                         "all-token 'reasoning' regression anchor.")

    # ---- 2. encode targets (frozen DINOv2/SigLIP) --------------------------- #
    tgt_path, base_path = out_dir / "targets.npz", out_dir / "baseline_inputs.npz"
    if args.force_encode or not (tgt_path.is_file() and base_path.is_file()):
        print("[run_all] encoding targets + baseline inputs ...", flush=True)
        encode_targets.encode_all(clips, out_dir=out_dir, device=device, batch_size=args.batch_size)
    else:
        print("[run_all] reusing existing targets.npz + baseline_inputs.npz", flush=True)

    T = np.load(tgt_path, allow_pickle=True)
    B = np.load(base_path, allow_pickle=True)
    clip_ids = [str(x) for x in T["clip_ids"]]
    assert [str(x) for x in B["clip_ids"]] == clip_ids, "targets/baselines clip order mismatch"

    # Guard against a stale reused targets.npz built over a DIFFERENT clip set
    # (e.g. a prior --limit run, or clips added/removed on the PVC). Every id in
    # the cache must resolve in the current discovery (id2clip), else id2clip[cid]
    # would KeyError deep in feature building. A subset is fine (encode_targets may
    # skip corrupt clips); an id absent from discovery is not.
    stale = [cid for cid in clip_ids if cid not in id2clip]
    if stale:
        raise SystemExit(
            f"[run_all] targets.npz has {len(stale)} clip_ids absent from current discovery "
            f"(e.g. {stale[:3]}); it is stale for this --gt-base/--cache-root/--limit. "
            "Re-run with --force-encode."
        )

    # ---- 3. reasoning features (single-load, region-isolated) --------------- #
    feat, keep = _build_reasoning_features(clip_ids, id2clip, out_dir, force=args.force_features)

    # align every array to the kept rows
    kmask = np.asarray(keep, dtype=bool)
    clip_ids = [c for c, k in zip(clip_ids, kmask) if k]
    n_dropped = int((~kmask).sum())

    def _sel(a):
        return np.asarray(a)[kmask]

    final_dino_cls = _sel(T["final_dino_cls"]).astype(np.float32)
    final_siglip = _sel(T["final_siglip"]).astype(np.float32)
    final_dino_patch = _sel(T["final_dino_patch"]).astype(np.float32)
    traj = _sel(T["traj_dino_cls"]).astype(np.float32)               # [N,K,d]
    first_dino_cls = _sel(B["first_dino_cls"]).astype(np.float32)
    first_siglip = _sel(B["first_siglip"]).astype(np.float32)
    prompt_siglip = _sel(B["prompt_siglip"]).astype(np.float32)

    # reasoning_* are already reduced to the kept ids (rebuild appends only kept clips;
    # reuse saved kept ids). If a length ever disagrees with clip_ids, re-apply kmask.
    def _align_feat(a):
        a = np.asarray(a)
        return a[kmask] if a.shape[0] != len(clip_ids) else a

    reasoning_global = _align_feat(feat["reasoning_global"]).astype(np.float32)
    reasoning_think_global = _align_feat(feat["reasoning_think_global"]).astype(np.float32)
    reasoning_answer_global = _align_feat(feat["reasoning_answer_global"]).astype(np.float32)
    reasoning_seq = _align_feat(feat["reasoning_seq"])
    reasoning_think_seq = _align_feat(feat["reasoning_think_seq"])
    reasoning_answer_seq = _align_feat(feat["reasoning_answer_seq"])
    answer_differs = _align_feat(feat["answer_differs"]).astype(bool)
    answer_truncated = _align_feat(feat["answer_truncated"]).astype(bool)
    num_answer_tokens = _align_feat(feat["num_answer_tokens"]).astype(np.int64)
    n_think_arr = _align_feat(feat["n_think"]).astype(np.int64)
    n_answer_arr = _align_feat(feat["n_answer"]).astype(np.int64)

    N = len(clip_ids)
    splits = np.array([cid.split("/")[0] for cid in clip_ids])
    tasks = np.array(["/".join(cid.split("/")[:2]) for cid in clip_ids])   # family = split/task
    idxs = np.array([cid.split("/")[-1] for cid in clip_ids])
    print(f"[run_all] N={N} usable clips (dropped {n_dropped}); "
          f"splits={dict(zip(*np.unique(splits, return_counts=True)))}", flush=True)

    # feature blocks (full-N)
    blocks = {
        "prompt": prompt_siglip,
        "first": np.hstack([first_dino_cls, first_siglip]),
        "reasoning": reasoning_global,
        "reasoning_think": reasoning_think_global,
        "reasoning_answer": reasoning_answer_global,
    }
    print(f"[run_all] answer meta: differs(strict-subslice)={float(answer_differs.mean()):.3f} "
          f"truncated(overflow-window)={float(answer_truncated.mean()):.3f} "
          f"| num_answer median={int(np.median(num_answer_tokens))} "
          f"n_think median={int(np.median(n_think_arr))} n_answer median={int(np.median(n_answer_arr))}",
          flush=True)

    def build_X(cond, rows):
        names = CONDITIONS[cond]
        if not names:
            return np.zeros((len(rows), 0), dtype=np.float32)
        return np.hstack([blocks[b][rows] for b in names]).astype(np.float32)

    dataset_splits = sorted(np.unique(splits).tolist())
    cv_schemes = ["within_family", "cross_family"]

    # ---- 4. probing loop ---------------------------------------------------- #
    probe_rows = []          # flat list of metric records
    incr_rows = []           # incremental deltas
    for ds in dataset_splits:
        srows = np.where(splits == ds)[0]
        s_fam, s_idx = tasks[srows], idxs[srows]

        # spatial target: unsupervised per-split PCA of the patch grid (target-only, no X)
        patch_flat = final_dino_patch[srows].reshape(len(srows), -1)
        try:
            from sklearn.decomposition import PCA

            nc = int(min(PATCH_PCA, len(srows) - 1, patch_flat.shape[1]))
            patch_target = PCA(n_components=nc, svd_solver="randomized", random_state=SEED).fit_transform(patch_flat)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"[run_all] patch PCA failed for {ds}: {exc}; using raw mean-pool")
            patch_target = final_dino_patch[srows].mean(axis=1)

        targets_ds = {
            "dino_cls": final_dino_cls[srows],
            "siglip": final_siglip[srows],
            "dino_patch": patch_target,
        }

        for cv in cv_schemes:
            folds = (_within_family_folds(s_fam, s_idx) if cv == "within_family"
                     else _group_kfold_folds(s_fam))
            for tname, Y in targets_ds.items():
                for probe in TARGET_PROBES[tname]:
                    cond_metrics = {}
                    for cond in CONDITIONS:
                        Xmat = build_X(cond, srows)
                        pred = _run_cv(Xmat, Y, folds, probe, device)
                        m = _metrics(pred, Y)
                        cond_metrics[cond] = m
                        probe_rows.append({
                            "split": ds, "cv": cv, "target": tname, "probe": probe,
                            "condition": cond, **m,
                        })
                    # one incremental row PER reasoning variant, all vs the SAME baseline
                    base = cond_metrics[BASELINE_COND]
                    for variant, spec in REASONING_VARIANTS.items():
                        full = cond_metrics[spec["full"]]
                        ronly = cond_metrics[spec["only"]]
                        incr_rows.append({
                            "split": ds, "cv": cv, "target": tname, "probe": probe,
                            "variant": variant,
                            "baseline_cos": base["cos"], "full_cos": full["cos"],
                            "delta_cos": full["cos"] - base["cos"],
                            "baseline_top5": base["top5"], "full_top5": full["top5"],
                            "delta_top5": full["top5"] - base["top5"],
                            "baseline_r2": base["r2"], "full_r2": full["r2"],
                            "delta_r2": full["r2"] - base["r2"],
                            "reasoning_only_cos": ronly["cos"], "mean_cos": cond_metrics["mean"]["cos"],
                        })
                    prim = cond_metrics[REASONING_VARIANTS[PRIMARY_VARIANT]["full"]]
                    print(f"[run_all] {ds:16s} {cv:13s} {tname:10s} {probe:5s} base_cos={base['cos']:.3f} | "
                          + " ".join(
                              f"{v.replace('reasoning', 'r'):>8s} Dcos={cond_metrics[s['full']]['cos'] - base['cos']:+.3f}"
                              for v, s in REASONING_VARIANTS.items())
                          + f" | *{PRIMARY_VARIANT} Dtop5={prim['top5'] - base['top5']:+.3f}",
                          flush=True)

    # ---- 5a. control: matched vs mismatched within family ------------------- #
    control = {}
    for ds in dataset_splits:
        srows = np.where(splits == ds)[0]
        s_fam, s_idx = tasks[srows], idxs[srows]
        folds = _within_family_folds(s_fam, s_idx)
        Y = final_dino_cls[srows]
        pred = _run_cv(build_X(FULL_COND, srows), Y, folds, "ridge", device)
        Pn, Tn = _unit(pred), _unit(Y)
        matched, mismatched, wf_top1 = [], [], []
        for fam in np.unique(s_fam):
            members = np.where(s_fam == fam)[0]
            if members.size < 2:
                continue
            for i in members:
                matched.append(float(Pn[i] @ Tn[i]))
                others = members[members != i]
                mismatched.append(float((Pn[i] @ Tn[others].T).mean()))
                sims = Pn[i] @ Tn[members].T
                wf_top1.append(float(members[int(np.argmax(sims))] == i))
        control[ds] = {
            "matched_cos": float(np.mean(matched)) if matched else float("nan"),
            "mismatched_cos": float(np.mean(mismatched)) if mismatched else float("nan"),
            "gap": (float(np.mean(matched) - np.mean(mismatched)) if matched else float("nan")),
            "within_family_top1": float(np.mean(wf_top1)) if wf_top1 else float("nan"),
            "chance_within_family_top1": float(np.mean([1.0 / np.sum(s_fam == f)
                                                        for f in np.unique(s_fam) if np.sum(s_fam == f) >= 2]))
            if len(s_fam) else float("nan"),
        }

    # ---- 5c. answer-vs-think subset control -------------------------------- #
    # reasoning_answer degenerates to (post-gen) THINK when the true answer overflows
    # the cached window; the answer-SPECIFIC signal is only interpretable on the
    # subset where the tail is a STRICT sub-slice (answer_differs==True). Per-row
    # cosine is subset-independent, so we CV once (full set) then average Δ over the
    # subset -- no separate small-n CV needed.
    answer_control = {
        "answer_differs_fraction": float(answer_differs.mean()) if len(answer_differs) else float("nan"),
        "answer_truncated_fraction": float(answer_truncated.mean()) if len(answer_truncated) else float("nan"),
        "by_split_cv": {},
    }
    for ds in dataset_splits:
        srows = np.where(splits == ds)[0]
        s_fam, s_idx = tasks[srows], idxs[srows]
        for cv in cv_schemes:
            folds = (_within_family_folds(s_fam, s_idx) if cv == "within_family"
                     else _group_kfold_folds(s_fam))
            Y = final_dino_cls[srows]
            pred_base = _run_cv(build_X(BASELINE_COND, srows), Y, folds, "ridge", device)
            pred_ans = _run_cv(build_X("reasoning_answer+first+prompt", srows), Y, folds, "ridge", device)
            d_row = _cos_rows(pred_ans, Y) - _cos_rows(pred_base, Y)   # per-row incremental cos
            diff = answer_differs[srows]
            answer_control["by_split_cv"][f"{ds}/{cv}"] = {
                "delta_cos_all": float(d_row.mean()),
                "delta_cos_answer_differs": float(d_row[diff].mean()) if diff.any() else float("nan"),
                "n_all": int(d_row.size),
                "n_answer_differs": int(diff.sum()),
            }

    # ---- 5b. trajectory: global-vs-sequential (per variant) ---------------- #
    # trajectory[ds][variant] = {...}. Run for every TRAJ_VARIANTS so the
    # order-sensitivity (ordered vs slot-shuffled) is tested on the region-isolated
    # sequences too, not just the confounded all-token one. base_pf is the same
    # baseline for every variant, so it is computed once per split.
    variant_seq = {
        "reasoning": reasoning_seq,
        "reasoning_think": reasoning_think_seq,
        "reasoning_answer": reasoning_answer_seq,
    }
    trajectory = {}
    if not args.skip_traj:
        rng = np.random.default_rng(SEED)
        R = rng.standard_normal((reasoning_seq.shape[-1], RP_DIM)).astype(np.float32) / np.sqrt(RP_DIM)
        later = slice(K_TRAJ // 2, K_TRAJ)
        for ds in dataset_splits:
            srows = np.where(splits == ds)[0]
            s_fam, s_idx = tasks[srows], idxs[srows]
            folds = _within_family_folds(s_fam, s_idx)
            traj_ds = traj[srows]                          # [n,K,d]
            traj_mean = traj_ds.mean(axis=1)               # [n,d]
            base_pf = _ridge_repeated_cv(build_X(BASELINE_COND, srows), traj_mean, traj_ds, folds)
            trajectory[ds] = {}
            for variant in TRAJ_VARIANTS:
                try:
                    full_cond = REASONING_VARIANTS[variant]["full"]
                    glob_pf = _ridge_repeated_cv(build_X(full_cond, srows), traj_mean, traj_ds, folds)
                    seq_rp = (variant_seq[variant][srows].astype(np.float32) @ R)   # [n,S,RP_DIM]
                    seq_pf = _seq_head_cv(seq_rp, traj_ds, folds, device)
                    # estimator-matched order test: SAME head on slot-shuffled input.
                    seq_shuf_pf = _seq_head_cv(_shuffle_slots(seq_rp), traj_ds, folds, device)
                    trajectory[ds][variant] = {
                        "perframe_baseline_repeated": base_pf.tolist(),
                        "perframe_reasoning_global_repeated": glob_pf.tolist(),
                        "perframe_reasoning_sequential": seq_pf.tolist(),
                        "perframe_reasoning_sequential_shuffled": seq_shuf_pf.tolist(),
                        "global_adds_over_baseline_mean": float((glob_pf - base_pf).mean()),
                        "seq_gap_over_global_mean": float((seq_pf - glob_pf).mean()),
                        "seq_gap_over_global_later": float((seq_pf[later] - glob_pf[later]).mean()),
                        # order-sensitivity: ordered minus slot-shuffled (same estimator)
                        "seq_gap_over_shuffled_mean": float((seq_pf - seq_shuf_pf).mean()),
                        "seq_gap_over_shuffled_later": float((seq_pf[later] - seq_shuf_pf[later]).mean()),
                    }
                    tt = trajectory[ds][variant]
                    print(f"[run_all] traj {ds} {variant}: global_adds={tt['global_adds_over_baseline_mean']:+.3f} "
                          f"seq_gap_vs_global_later={tt['seq_gap_over_global_later']:+.3f} "
                          f"seq_gap_vs_shuffled_later={tt['seq_gap_over_shuffled_later']:+.3f}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(f"[run_all] trajectory analysis failed for {ds}/{variant}: {exc}")
                    trajectory[ds][variant] = {"error": str(exc)}

    # ---- 6. decision -------------------------------------------------------- #
    def _primary(cv, variant):
        rows = [r for r in incr_rows if r["target"] == PRIMARY_TARGET and r["probe"] == "ridge"
                and r["cv"] == cv and r["variant"] == variant]
        return {
            "delta_cos": float(np.mean([r["delta_cos"] for r in rows])) if rows else float("nan"),
            "delta_top5": float(np.mean([r["delta_top5"] for r in rows])) if rows else float("nan"),
            "reasoning_only_cos": float(np.mean([r["reasoning_only_cos"] for r in rows])) if rows else float("nan"),
            "mean_cos": float(np.mean([r["mean_cos"] for r in rows])) if rows else float("nan"),
        }

    def _adds(summary):
        return (summary["delta_cos"] >= COS_EPS) or (summary["delta_top5"] >= TOP5_EPS)

    # per-variant primary-target (final DINOv2 CLS, ridge) summary, both CV schemes
    variant_summary = {}
    for v in REASONING_VARIANTS:
        w, c = _primary("within_family", v), _primary("cross_family", v)
        variant_summary[v] = {
            "within_family": w, "cross_family": c,
            "adds_within": bool(_adds(w)), "adds_cross": bool(_adds(c)),
        }

    # headline verdict is keyed on the PRE-REGISTERED primary variant (reasoning_think)
    prim = variant_summary[PRIMARY_VARIANT]
    within, cross = prim["within_family"], prim["cross_family"]
    adds_within, adds_cross = prim["adds_within"], prim["adds_cross"]
    # secondary region-isolated variants (exclude the all-token confounded block)
    secondary_variants = [v for v in REASONING_VARIANTS if v != "reasoning"]
    secondary_cross = [v for v in secondary_variants if variant_summary[v]["adds_cross"]]

    # spatial signal: patch incremental notably above cls incremental (cross, ridge, primary variant)
    def _delta(target, cv, variant):
        rows = [r for r in incr_rows if r["target"] == target and r["probe"] == "ridge"
                and r["cv"] == cv and r["variant"] == variant]
        return float(np.mean([r["delta_cos"] for r in rows])) if rows else float("nan")

    patch_gap = (_delta("dino_patch", "cross_family", PRIMARY_VARIANT)
                 - _delta("dino_cls", "cross_family", PRIMARY_VARIANT))

    def _traj_mean(key, variant):
        vals = [trajectory[ds][variant][key] for ds in dataset_splits
                if variant in trajectory.get(ds, {}) and key in trajectory[ds][variant]]
        return float(np.nanmean(vals)) if vals else float("nan")

    # "is it sequential" is decided by the ESTIMATOR-MATCHED order test (ordered vs
    # slot-shuffled through the SAME attention head) on the PRIMARY variant, NOT the
    # estimator-confounded attention-vs-ridge-repeated gap (kept only for context).
    seq_gap = _traj_mean("seq_gap_over_shuffled_later", PRIMARY_VARIANT)     # decisive
    seq_gap_vs_global = _traj_mean("seq_gap_over_global_later", PRIMARY_VARIANT)  # context only
    seq_or_spatial = ((not np.isnan(seq_gap) and seq_gap >= SEQ_GAP_EPS)
                      or (not np.isnan(patch_gap) and patch_gap >= SPATIAL_GAP_EPS))

    if not adds_within and not adds_cross:
        verdict_key = "NO_SIGNAL"
        verdict = (f"Region-isolated reasoning (primary = {PRIMARY_VARIANT}) adds nothing over "
                   "first-frame+prompt in either CV scheme -> even after removing the image/instruction "
                   "re-encoding redundancy (confound #1) and pooling the committed-answer span, the "
                   "frozen reasoning cache lacks non-redundant solution structure. DO NOT build "
                   "FiLM/adaLN or cross-attn on these features; change the cache extraction (e.g. "
                   "condition on observed motion, not a plan-from-one-frame) or abandon.")
        if secondary_cross:
            verdict += (f" CAVEAT: secondary variant(s) {secondary_cross} cleared the cross-family "
                        "threshold; treat as EXPLORATORY (multiple comparisons across variants x CV x "
                        "targets) and confirm on both CV schemes + both encoders before acting.")
    elif adds_cross and seq_or_spatial:
        verdict_key = "SIGNAL_SEQUENTIAL"
        verdict = (f"Region-isolated reasoning ({PRIMARY_VARIANT}) adds signal that generalizes across "
                   "families AND is SEQUENTIAL/SPATIAL (temporal trajectory or patch-grid structure "
                   "beyond a single pooled vector). Use CROSS-ATTENTION over reasoning tokens; do NOT "
                   "pool to one vector.")
    elif adds_cross and not seq_or_spatial:
        verdict_key = "SIGNAL_GLOBAL"
        verdict = (f"Region-isolated reasoning ({PRIMARY_VARIANT}) adds signal that generalizes across "
                   "families and is well captured by a single pooled vector (global). FiLM/adaLN "
                   "conditioning is justified.")
    else:  # adds_within and not adds_cross
        verdict_key = "WITHIN_ONLY"
        verdict = (f"Region-isolated reasoning ({PRIMARY_VARIANT}) is decodable WITHIN families seen in "
                   "training but NOT across held-out families -> it will not generalize to OOD tasks. "
                   "Any conditioning built on it is unlikely to help VBVR-Bench OOD.")

    decision = {
        "verdict_key": verdict_key,
        "verdict": verdict,
        "primary_variant": PRIMARY_VARIANT,
        "primary_target": PRIMARY_TARGET,
        "per_variant": {v: {
            "within_family": variant_summary[v]["within_family"],
            "cross_family": variant_summary[v]["cross_family"],
            "adds_within": variant_summary[v]["adds_within"],
            "adds_cross": variant_summary[v]["adds_cross"],
        } for v in REASONING_VARIANTS},
        "within_family": within, "cross_family": cross,
        "adds_signal_within_family": bool(adds_within),
        "adds_signal_cross_family": bool(adds_cross),
        "secondary_variants_adding_cross": secondary_cross,
        "patch_minus_cls_incremental_cross": float(patch_gap),
        "trajectory_seq_gap_later_mean": seq_gap,  # ordered vs slot-shuffled (decisive)
        "trajectory_seq_vs_global_later_mean": seq_gap_vs_global,  # attention vs ridge (context)
        "structure_sequential_or_spatial": bool(seq_or_spatial),
        "answer_differs_fraction": answer_control["answer_differs_fraction"],
        "answer_truncated_fraction": answer_control["answer_truncated_fraction"],
        "thresholds": {"cos_eps": COS_EPS, "top5_eps": TOP5_EPS,
                       "seq_gap_eps": SEQ_GAP_EPS, "spatial_gap_eps": SPATIAL_GAP_EPS},
    }

    # ---- write results ------------------------------------------------------ #
    results = {
        "meta": {
            "n_clips_usable": N, "n_dropped": n_dropped,
            "by_split": {ds: int((splits == ds).sum()) for ds in dataset_splits},
            "n_families": int(len(np.unique(tasks))),
            "inferred_dims": dims, "k_traj": K_TRAJ, "n_slots": N_SLOTS,
            "gt_base": args.gt_base, "cache_root": args.cache_root,
            "encoders": {"dinov2": encode_targets.DINOV2_ID, "siglip": encode_targets.SIGLIP_ID},
            "conditions": {k: v for k, v in CONDITIONS.items()},
            "reasoning_variants": REASONING_VARIANTS,
            "primary_variant": PRIMARY_VARIANT,
            "answer_stats": {
                "num_answer_tokens_median": int(np.median(num_answer_tokens)) if N else 0,
                "n_think_median": int(np.median(n_think_arr)) if N else 0,
                "n_answer_median": int(np.median(n_answer_arr)) if N else 0,
                "answer_differs_fraction": answer_control["answer_differs_fraction"],
                "answer_truncated_fraction": answer_control["answer_truncated_fraction"],
            },
        },
        "probes": probe_rows,
        "incremental": incr_rows,
        "control_matched_vs_mismatched": control,
        "control_answer_vs_think": answer_control,
        "trajectory_global_vs_sequential": trajectory,
        "decision": decision,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    _write_report(out_dir, results)

    # ---- final stdout summary ---------------------------------------------- #
    print("\n================ DECODABILITY PROBE SUMMARY ================", flush=True)
    print(f"clips={N} (dropped {n_dropped})  families={results['meta']['n_families']}  "
          f"splits={results['meta']['by_split']}", flush=True)
    print(f"PRIMARY target={PRIMARY_TARGET} (Ridge), incremental over {BASELINE_COND}. "
          f"Per-variant Δcos (within | cross), * = pre-registered primary:", flush=True)
    for v in REASONING_VARIANTS:
        vs = variant_summary[v]
        star = "*" if v == PRIMARY_VARIANT else " "
        print(f" {star}{v:16s}: within Dcos={vs['within_family']['delta_cos']:+.4f} "
              f"Dtop5={vs['within_family']['delta_top5']:+.4f} (adds={vs['adds_within']}) | "
              f"cross Dcos={vs['cross_family']['delta_cos']:+.4f} "
              f"Dtop5={vs['cross_family']['delta_top5']:+.4f} (adds={vs['adds_cross']})", flush=True)
    print(f"  answer subset: differs(strict-subslice)={answer_control['answer_differs_fraction']:.3f} "
          f"truncated(overflow)={answer_control['answer_truncated_fraction']:.3f}", flush=True)
    print(f"  patch-minus-cls incremental (cross, {PRIMARY_VARIANT})   = {patch_gap:+.4f}", flush=True)
    print(f"  trajectory seq-gap vs SHUFFLED (later, {PRIMARY_VARIANT}) = {seq_gap:+.4f}  (decisive)", flush=True)
    print(f"  trajectory seq-gap vs global   (later, {PRIMARY_VARIANT}) = {seq_gap_vs_global:+.4f}  (context)", flush=True)
    for ds in dataset_splits:
        c = control[ds]
        print(f"  control[{ds}]: matched={c['matched_cos']:.3f} mismatched={c['mismatched_cos']:.3f} "
              f"gap={c['gap']:+.3f} wf_top1={c['within_family_top1']:.3f}", flush=True)
    print(f"\nVERDICT [{verdict_key}]: {verdict}", flush=True)
    print(f"\nwrote: {out_dir}/results.json , {out_dir}/report.md , "
          f"{out_dir}/{FEATURES_FILE} , {out_dir}/targets.npz", flush=True)
    print("============================================================", flush=True)


# --------------------------------------------------------------------------- #
# report.md
# --------------------------------------------------------------------------- #
def _write_report(out_dir: Path, results: dict) -> None:
    m, d = results["meta"], results["decision"]
    incr = results["incremental"]
    L = []
    L.append("# VLM reasoning-cache decodability probe — report\n")
    L.append("_Throwaway research probe. Does the frozen Qwen3-VL reasoning cache carry a "
             "decodable representation of the target video structure that is **incremental** over "
             "first-frame + prompt, and is it **global** or **sequential/spatial**?_\n")
    L.append(f"- clips (usable): **{m['n_clips_usable']}** (dropped {m['n_dropped']})  "
             f"| families: {m['n_families']}  | by split: {m['by_split']}")
    L.append(f"- encoders: DINOv2 `{m['encoders']['dinov2']}`, SigLIP `{m['encoders']['siglip']}`  "
             f"| reasoning dims: {m['inferred_dims']}")
    L.append(f"- baseline = `{BASELINE_COND}`  | reasoning variants tested: "
             + ", ".join(f"`{v}`" for v in m["reasoning_variants"])
             + f"  | pre-registered primary = `{d['primary_variant']}`\n")
    a = m.get("answer_stats", {})
    L.append(f"- answer isolation: num_answer median {a.get('num_answer_tokens_median', '?')}, "
             f"n_think median {a.get('n_think_median', '?')}, n_answer median {a.get('n_answer_median', '?')}; "
             f"strict-subslice fraction {a.get('answer_differs_fraction', float('nan')):.3f}, "
             f"truncated (answer overflowed window) fraction {a.get('answer_truncated_fraction', float('nan')):.3f}\n")

    L.append("## VERDICT\n")
    L.append(f"**[{d['verdict_key']}]** {d['verdict']}\n")

    L.append("## Decision table\n")
    L.append("| Outcome | Fires when | Implication | This run |")
    L.append("|---|---|---|---|")
    fired = d["verdict_key"]
    rows = [
        ("NO_SIGNAL", "reasoning adds ~nothing over baseline (both CV schemes)",
         "cache lacks non-redundant solution structure -> change extraction or abandon; DO NOT build FiLM"),
        ("SIGNAL_GLOBAL", "adds signal cross-family, captured by a pooled vector",
         "FiLM / adaLN conditioning justified"),
        ("SIGNAL_SEQUENTIAL", "adds signal cross-family AND sequential/spatial",
         "cross-attention over reasoning tokens, no pooling"),
        ("WITHIN_ONLY", "decodable within-family but not cross-family",
         "won't generalize (OOD) — conditioning unlikely to help VBVR OOD"),
    ]
    for key, when, impl in rows:
        L.append(f"| {'**-> ' + key + '**' if key == fired else key} | {when} | {impl} | "
                 f"{'**YES**' if key == fired else ''} |")
    L.append("")

    L.append("## Headline — per-variant incremental decodability (primary target = final-frame DINOv2 CLS, Ridge)\n")
    L.append("_All-token `reasoning` is the confounded prior block (image/instruction re-encoding "
             "overlaps `first`); `reasoning_think` / `reasoning_answer` remove that redundancy. "
             "The verdict is keyed on the pre-registered primary (**bold row**)._\n")
    L.append("| variant | CV scheme | Δcos | Δtop5 | reasoning-only cos | chance cos | adds signal? |")
    L.append("|---|---|---|---|---|---|---|")
    pv = d["per_variant"]
    for v in m["reasoning_variants"]:
        is_primary = (v == d["primary_variant"])
        vname = f"**{v}**" if is_primary else v
        for cv_label, cv_key in (("within-family", "within_family"), ("cross-family", "cross_family")):
            s = pv[v][cv_key]
            adds = pv[v]["adds_within" if cv_key == "within_family" else "adds_cross"]
            chance = f"{s['mean_cos']:.3f}" if cv_key == "within_family" else "—"
            L.append(f"| {vname} | {cv_label} | {s['delta_cos']:+.4f} | {s['delta_top5']:+.4f} | "
                     f"{s['reasoning_only_cos']:.3f} | {chance} | {'YES' if adds else 'no'} |")
    if d.get("secondary_variants_adding_cross"):
        L.append(f"\n_Note: secondary variant(s) {d['secondary_variants_adding_cross']} cleared the "
                 "cross-family threshold. Treat as exploratory (multiple comparisons); confirm on both "
                 "CV schemes and both encoders before acting._\n")
    else:
        L.append("")

    L.append("## Answer-vs-think subset control (final-frame DINOv2 CLS, Ridge)\n")
    L.append("_`reasoning_answer` degenerates toward the whole post-gen THINK when the true answer "
             "overflows the cached window; its answer-SPECIFIC value is only interpretable on the "
             "`answer_differs` (strict sub-slice) subset._\n")
    ac = results.get("control_answer_vs_think", {})
    L.append("| split/CV | Δcos (all) | Δcos (answer_differs) | n all | n differs |")
    L.append("|---|---|---|---|---|")
    for k, v in ac.get("by_split_cv", {}).items():
        L.append(f"| {k} | {v['delta_cos_all']:+.4f} | {v['delta_cos_answer_differs']:+.4f} | "
                 f"{v['n_all']} | {v['n_answer_differs']} |")
    L.append("")

    L.append("## Incremental Δ across all (split × CV × target × probe × variant)\n")
    L.append("| split | CV | target | probe | variant | base cos | full cos | Δcos | Δtop5 | Δr² |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in incr:
        L.append(f"| {r['split']} | {r['cv']} | {r['target']} | {r['probe']} | {r.get('variant', '?')} | "
                 f"{r['baseline_cos']:.3f} | {r['full_cos']:.3f} | {r['delta_cos']:+.4f} | "
                 f"{r['delta_top5']:+.3f} | {r['delta_r2']:+.3f} |")
    L.append("")

    L.append("## Control — matched vs mismatched (within family; reasoning+baseline Ridge → final CLS)\n")
    L.append("| split | matched cos | mismatched cos | gap | within-family top-1 | chance top-1 |")
    L.append("|---|---|---|---|---|---|")
    for ds, cc in results["control_matched_vs_mismatched"].items():
        L.append(f"| {ds} | {cc['matched_cos']:.3f} | {cc['mismatched_cos']:.3f} | {cc['gap']:+.3f} | "
                 f"{cc['within_family_top1']:.3f} | {cc['chance_within_family_top1']:.3f} |")
    L.append("\n_matched >> mismatched ⇒ the decode is instance-specific, not just family/scene priors._\n")

    if results["trajectory_global_vs_sequential"]:
        L.append("## Global vs sequential (trajectory of K DINOv2-CLS frames), per variant\n")
        L.append("| split | variant | global adds over baseline | seq gap vs global (later) | **seq gap vs SHUFFLED (later)** |")
        L.append("|---|---|---|---|---|")
        for ds, per_var in results["trajectory_global_vs_sequential"].items():
            for variant, tt in per_var.items():
                if "error" in tt:
                    L.append(f"| {ds} | {variant} | error: {tt['error']} | | |")
                    continue
                L.append(f"| {ds} | {variant} | {tt['global_adds_over_baseline_mean']:+.3f} | "
                         f"{tt['seq_gap_over_global_later']:+.3f} | "
                         f"**{tt.get('seq_gap_over_shuffled_later', float('nan')):+.3f}** |")
        L.append("\n_The decisive, estimator-matched test is **seq gap vs SHUFFLED**: the SAME attention "
                 "head on ordered vs per-clip slot-shuffled reasoning. Ordered ≫ shuffled (≥ threshold) ⇒ "
                 "slot ORDER carries decodable temporal structure ⇒ favors cross-attention over pooling. "
                 "The 'seq gap vs global' column is estimator-confounded (attention vs ridge-repeated) and "
                 "is shown for context only._\n")

    L.append("## Method notes\n")
    L.append("- Every metric goes through the SAME pipeline; the headline is always **incremental over "
             "first-frame+prompt** so pure scene/first-frame recovery cannot masquerade as success.")
    L.append("- **Confound #1 (redundancy):** the all-token `reasoning` block re-encodes the first frame "
             "(image tokens) which overlaps the `first` baseline, biasing its incremental Δ toward 0. "
             "`reasoning_think` keeps only THINK tokens (`token_region==3`); `reasoning_answer` keeps only "
             "the committed-answer tail = the last `min(num_answer_tokens, n_postgen_think)` tokens of the "
             "THINK ∩ post-gen view (so the ~16-token prefill reasoning stub can never enter the tail).")
    L.append("- **Confound #2 (lossy pooling):** the global headline still mean-pools; the trajectory "
             "attention head (per variant) is the less-lossy order-preserving probe run alongside it.")
    L.append("- **Sequential-trajectory caveat (`reasoning_think`):** its THINK block spans the "
             "NON-contiguous prefill reasoning stub (~16 tokens) plus the post-gen deliberation, so "
             "contiguous slot-binning places a trace discontinuity inside slot 0. An order-sensitive head "
             "could exploit that positional jump, so the decisive ordered-vs-shuffled test on the PRIMARY "
             "(`reasoning_think`) can slightly OVER-report order-sensitivity. `reasoning_answer_seq` is "
             "contiguous (post-gen only) — cross-check it before reading any SIGNAL_SEQUENTIAL as real.")
    L.append("- **Spatial (`dino_patch`) target basis:** the unsupervised patch-grid PCA is fit ONCE per "
             "split over ALL rows (not per-fold), a mild target-side cross-fold leak. It is target-only "
             "and the identical transform is applied under baseline and reasoning conditions, so it "
             "largely cancels in the incremental Δ and does NOT touch the primary `dino_cls` verdict; it "
             "only affects the secondary `patch_gap` spatial signal.")
    L.append("- **Truncation caveat:** for the ~37% of clips whose answer overflows the cached window "
             "(`answer_truncated`), `reasoning_answer` is a truncated tail with no deliberation left and "
             "converges to the post-gen THINK block; the answer-specific contrast is read on the "
             "`answer_differs` subset only. Note `answer_truncated` is defined here as "
             "`num_answer_tokens > n_postgen_think` (the ~768-token post-gen window), so it is a slight "
             "OVER-count of the task's quoted 37.4%, which was measured against the ~784-token cached "
             "THINK count; the tail slice itself always clamps correctly to `min(num_answer, n_postgen_think)`.")
    L.append("- Per-fold `StandardScaler` fit on TRAIN only (centers + scales → removes Qwen massive "
             "activations, no leakage). MLP additionally PCA-reduces wide inputs (≤256) on train only.")
    L.append("- Reasoning X: global = per-layer mean-pool over tokens, flattened `[8×4096]`; sequential = "
             f"tokens binned into {results['meta']['n_slots']} order-preserving slots, random-projected to "
             f"{RP_DIM}-d for the attention head.")
    L.append("- Splits: within-family (leave-1-of-5-out) and cross-family (GroupKFold over whole families); "
             "run independently for In-Domain vs Out-of-Domain.")
    L.append("- **Multiple comparisons:** with 3 variants × 2 CV × 3 targets × 2 probes, the verdict is "
             f"keyed on the PRE-REGISTERED primary (`{results['decision']['primary_variant']}`, dino_cls, "
             "ridge, both CV schemes) and any secondary positive is flagged as exploratory only.")
    _per_split = max(m["by_split"].values()) if m.get("by_split") else "?"
    L.append("- **Small-N / low statistical power (SCREEN, not proof):** this run has only "
             f"~{m['n_clips_usable']} clips TOTAL, and every CV analysis runs PER dataset split "
             f"(≈{_per_split} clips, ~16 families, ~3 idx/family each), NOT the full set. A NULL "
             "here is Type-II-limited: it is a decisive screen for whether a strong signal exists, "
             "not high-powered proof of its absence. Read only the PRE-REGISTERED primary cell as "
             "the headline; every other cell is exploratory.")
    L.append(f"- Thresholds: Δcos≥{COS_EPS}, Δtop5≥{TOP5_EPS}, seq-gap≥{SEQ_GAP_EPS}, "
             f"spatial-gap≥{SPATIAL_GAP_EPS}.")
    (out_dir / "report.md").write_text("\n".join(L))
    print(f"[run_all] wrote {out_dir}/report.md", flush=True)


if __name__ == "__main__":
    main()
