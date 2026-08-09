#!/usr/bin/env python3
# ruff: noqa: E501
"""Decodability probe: does the FROZEN VLM reasoning cache contain a *decodable*
representation of the TARGET video structure, INCREMENTALLY over the
first-frame+prompt the generator already has — and is that structure GLOBAL or
SEQUENTIAL?

THROWAWAY research probe. Self-contained. Lives only under
``experiments/decodability_probe/``. Does NOT import from ``src/`` or
``scripts/`` — any tiny helper it needs is re-implemented here.

=========================================================================
THE ONE DECISIVE METRIC
=========================================================================
INCREMENTAL decodability:  Δ = metric(reasoning + baseline) − metric(baseline)
where baseline = first_frame + prompt (the info the generator already has).
A probe that only recovers first-frame content is reading the INPUT, not the
solution, so Δ (not the absolute number) is the headline.

=========================================================================
INTERFACES THIS FILE CODES TO  (built by the sibling ``data_io.py`` agent)
=========================================================================
A sibling agent builds ``experiments/decodability_probe/data_io.py`` exposing:

    list_clips(gt_base)              -> list[clip]        # opaque clip handles
    load_reasoning(clip, mode)       -> np.ndarray        # mode in {'global','seq'}
        'global' -> per-layer mean-pooled reasoning, shape [L, d] or [L*d]
        'seq'    -> capped token set,               shape [L, S, d] or [L*S, d]
    clip_id(clip)                    -> str
    family_of(clip)                  -> str               # task family
    split_of(clip)                   -> 'In-Domain_50' | 'Out-of-Domain_50'

and an ``encode_targets`` step that has ALREADY WRITTEN into OUT_DIR:

    targets.npz          (frozen-encoder embeddings of the GT)
    baseline_inputs.npz  (first-frame + prompt encodings)

Expected npz keys (canonical names below; we resolve flexibly against a list of
aliases, and print what we found, so the sibling can reconcile at integration):

    targets.npz:
        clip_ids           [N]        str/object   (REQUIRED for alignment)
        final_dinov2_cls   [N, d1]                 final_frame DINOv2 CLS  (PRIMARY target)
        final_dinov2_patch [N, P, d1]  (optional)  final_frame DINOv2 patch grid
        final_siglip_img   [N, d2]                 final_frame SigLIP image embed (secondary)
        traj_dinov2_cls    [N, K, d1]              K uniformly-sampled frames, DINOv2 CLS

    baseline_inputs.npz:
        clip_ids           [N]        str/object   (REQUIRED for alignment)
        first_dinov2_cls   [N, d1]                 first_frame DINOv2 CLS
        first_siglip_img   [N, d2]                 first_frame SigLIP image embed
        prompt_siglip_txt  [N, d2]                 prompt.txt SigLIP text embed

This file WRITES into OUT_DIR:  features.npz, results.json, report.md.

=========================================================================
NO-LEAKAGE DISCIPLINE (enforced throughout)
=========================================================================
Every scaler / PCA / feature-mean / Y-mean is fit on the TRAIN fold ONLY and
applied to the held-out test fold. Nothing is fit on the full set. The reasoning
feature-mean subtraction (removes Qwen "massive activations") is part of the
per-fold StandardScaler, refit every fold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

# ------------------------------------------------------------------------- #
# Paths / config
# ------------------------------------------------------------------------- #
DEFAULT_GT_BASE = "/outputs/vbvr-bench"
DEFAULT_OUT_DIR = "/outputs/analysis/decodability_probe"

# reasoning-global PCA dim (train-fit); tames massive activations + keeps Ridge
# tractable (p=8*4096=32768 raw features vs ~400 train rows).
GLOBAL_PCA_K = 200
# sequential token-dim reduction (train-fit PCA over the 4096-dim token space).
SEQ_TOKEN_PCA_K = 256
RIDGE_ALPHAS = np.logspace(-1.0, 4.0, 12)
RETRIEVAL_KS = (1, 5)

# candidate npz key aliases -> logical name (first hit wins; case-insensitive).
# The first entries are the ACTUAL keys written by the sibling encode_targets.py
# (final_dino_cls / final_dino_patch / final_siglip / traj_dino_cls, and
# first_dino_cls / first_siglip / prompt_siglip); the rest are tolerant fallbacks.
TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "final_dinov2_cls": (
        "final_dino_cls",  # encode_targets.py
        "final_dinov2_cls",
        "dinov2_cls",
        "final_frame_dinov2_cls",
        "y_dinov2_cls",
    ),
    "final_dinov2_patch": (
        "final_dino_patch",  # encode_targets.py
        "final_dinov2_patch",
        "dinov2_patch",
        "final_frame_dinov2_patch",
    ),
    "final_siglip_img": (
        "final_siglip",  # encode_targets.py
        "final_siglip_img",
        "siglip_img",
        "final_frame_siglip",
        "y_siglip",
    ),
    "traj_dinov2_cls": (
        "traj_dino_cls",  # encode_targets.py
        "traj_dinov2_cls",
        "trajectory_dinov2_cls",
        "traj",
        "traj_cls",
    ),
}
BASELINE_ALIASES: dict[str, tuple[str, ...]] = {
    "first_dinov2_cls": (
        "first_dino_cls",  # encode_targets.py
        "first_dinov2_cls",
        "ff_dinov2_cls",
        "first_frame_dinov2_cls",
    ),
    "first_siglip_img": (
        "first_siglip",  # encode_targets.py
        "first_siglip_img",
        "ff_siglip_img",
        "first_frame_siglip",
    ),
    "prompt_siglip_txt": (
        "prompt_siglip",  # encode_targets.py
        "prompt_siglip_txt",
        "siglip_txt",
        "prompt_text",
    ),
}


# ------------------------------------------------------------------------- #
# Data access abstraction (real -> data_io ; self-test -> a fake)
# ------------------------------------------------------------------------- #
class DataAccess:
    """Thin wrapper over the sibling ``data_io`` module.

    Kept behind an object so ``--self-test`` can inject a fake with the same
    surface without importing data_io / transformers / touching the PVC.

    NOTE: data_io does NOT expose module-level ``clip_id``/``family_of``/
    ``split_of`` functions — those are attributes/properties on the ``Clip``
    dataclass (``clip.clip_id`` / ``clip.family`` / ``clip.split``), and
    ``load_reasoning``'s sequential mode is spelled ``"sequential"`` (not
    ``"seq"``). This wrapper adapts to that real surface.
    """

    def __init__(self, gt_base: str, cache_root: str | None = None):
        self.gt_base = gt_base
        import data_io  # noqa: PLC0415  (lazy: real runs only; self-test bypasses)

        self._m = data_io
        self.cache_root = cache_root if cache_root is not None else data_io.DEFAULT_CACHE_ROOT

    def list_clips(self) -> list[Any]:
        return list(self._m.list_clips(self.gt_base, self.cache_root, require_cache=True))

    def load_reasoning(self, clip: Any, mode: str) -> np.ndarray:
        m = "sequential" if mode in ("seq", "sequential") else mode
        return np.asarray(self._m.load_reasoning(clip, mode=m))

    def clip_id(self, clip: Any) -> str:
        return str(clip.clip_id)

    def family_of(self, clip: Any) -> str:
        return str(clip.family)

    def split_of(self, clip: Any) -> str:
        return str(clip.split)


# ------------------------------------------------------------------------- #
# Feature building  (STREAM caches: load one clip, pool to a small vector, free)
# ------------------------------------------------------------------------- #
def build_or_load_features(
    da: DataAccess,
    out_dir: Path,
    *,
    rebuild: bool,
    build_seq: bool,
) -> dict[str, Any]:
    """Return {clip_ids, families, splits, global[N,Dg], seq[N,S,d]|None}.

    Streams ``load_reasoning`` per clip (each already pooled to a small vector by
    data_io), so we never hold all 500 raw [8,T,4096] caches in RAM. Caches the
    assembled matrices to ``features.npz`` for reuse.
    """
    fpath = out_dir / "features.npz"
    if fpath.exists() and not rebuild:
        z = np.load(fpath, allow_pickle=True)
        have_seq = "seq" in z.files
        if build_seq and not have_seq:
            # cached features were built WITHOUT seq but the caller now needs it ->
            # fall through and rebuild rather than silently skipping the seq battery.
            print(f"[features] cached {fpath} has no 'seq' but --build-seq requested -> rebuilding")
        else:
            print(
                f"[features] loaded cached {fpath} (N={len(z['clip_ids'])}, seq={'yes' if have_seq else 'no'})"
            )
            return {
                "clip_ids": z["clip_ids"].astype(str),
                "families": z["families"].astype(str),
                "splits": z["splits"].astype(str),
                "global": z["global"].astype(np.float32),
                "seq": z["seq"].astype(np.float16) if (have_seq and build_seq) else None,
            }

    clips = da.list_clips()
    print(f"[features] streaming {len(clips)} clips (build_seq={build_seq}) ...")
    clip_ids, families, splits = [], [], []
    g_rows: list[np.ndarray] = []
    s_rows: list[np.ndarray] = []
    t0 = time.time()
    for i, clip in enumerate(clips):
        g = np.asarray(da.load_reasoning(clip, "global"), dtype=np.float32).reshape(-1)
        g_rows.append(g)
        if build_seq:
            s = np.asarray(da.load_reasoning(clip, "seq"), dtype=np.float32)
            # normalise to [S, d]: [L,S,d] -> [L*S, d]; [S,d] kept; [L*d] disallowed.
            if s.ndim == 3:
                s = s.reshape(s.shape[0] * s.shape[1], s.shape[2])
            elif s.ndim != 2:
                raise ValueError(f"seq feature for clip {i} has ndim={s.ndim}, expected 2 or 3")
            s_rows.append(s.astype(np.float16))
        clip_ids.append(da.clip_id(clip))
        families.append(da.family_of(clip))
        splits.append(da.split_of(clip))
        if (i + 1) % 50 == 0:
            print(f"[features]   {i + 1}/{len(clips)}  ({time.time() - t0:.0f}s)")

    glob = np.stack(g_rows).astype(np.float32)
    out: dict[str, Any] = {
        "clip_ids": np.asarray(clip_ids, dtype=object).astype(str),
        "families": np.asarray(families, dtype=object).astype(str),
        "splits": np.asarray(splits, dtype=object).astype(str),
        "global": glob,
        "seq": None,
    }
    save_kwargs: dict[str, Any] = {k: out[k] for k in ("clip_ids", "families", "splits", "global")}
    if build_seq:
        # token counts can differ per clip; pad/truncate to the modal S so it is a dense array.
        S = int(np.median([r.shape[0] for r in s_rows]))
        d = s_rows[0].shape[1]
        seq = np.zeros((len(s_rows), S, d), dtype=np.float16)
        for j, r in enumerate(s_rows):
            n = min(S, r.shape[0])
            seq[j, :n] = r[:n]
        out["seq"] = seq
        save_kwargs["seq"] = seq
        print(f"[features] seq packed to [N={len(s_rows)}, S={S}, d={d}] (float16)")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(fpath, **save_kwargs)
    print(f"[features] wrote {fpath}  ({time.time() - t0:.0f}s total)")
    return out


# ------------------------------------------------------------------------- #
# npz loading + alignment
# ------------------------------------------------------------------------- #
def _resolve(z: Any, aliases: dict[str, tuple[str, ...]]) -> dict[str, np.ndarray]:
    lower = {f.lower(): f for f in z.files}
    found: dict[str, np.ndarray] = {}
    for logical, cands in aliases.items():
        for c in cands:
            if c.lower() in lower:
                found[logical] = np.asarray(z[lower[c.lower()]])
                break
    return found


def load_targets_and_baseline(
    out_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load targets.npz + baseline_inputs.npz. Returns (targets, baseline, tgt_ids, base_ids)."""
    tp, bp = out_dir / "targets.npz", out_dir / "baseline_inputs.npz"
    if not tp.exists():
        raise FileNotFoundError(
            f"missing {tp} — the encode_targets (data_io) step must write it first"
        )
    if not bp.exists():
        raise FileNotFoundError(
            f"missing {bp} — the encode_targets (data_io) step must write it first"
        )
    tz, bz = np.load(tp, allow_pickle=True), np.load(bp, allow_pickle=True)
    targets = _resolve(tz, TARGET_ALIASES)
    baseline = _resolve(bz, BASELINE_ALIASES)
    if "clip_ids" not in tz.files or "clip_ids" not in bz.files:
        raise KeyError(
            "both targets.npz and baseline_inputs.npz must contain a 'clip_ids' array for alignment"
        )
    print(f"[npz] targets keys found: {sorted(targets)}   (file had {sorted(tz.files)})")
    print(f"[npz] baseline keys found: {sorted(baseline)}  (file had {sorted(bz.files)})")
    return (
        targets,
        baseline,
        np.asarray(tz["clip_ids"]).astype(str),
        np.asarray(bz["clip_ids"]).astype(str),
    )


def align_all(
    feats: dict[str, Any],
    targets: dict[str, np.ndarray],
    baseline: dict[str, np.ndarray],
    tgt_ids: np.ndarray,
    base_ids: np.ndarray,
) -> dict[str, Any]:
    """Intersect clip_ids across features / targets / baseline; reindex everything to one order."""
    f_ids = feats["clip_ids"]
    common = sorted(set(f_ids) & set(tgt_ids) & set(base_ids))
    if not common:
        raise RuntimeError("no common clip_ids across features/targets/baseline — schema mismatch")
    dropped = len(set(f_ids)) - len(common)
    if dropped:
        print(
            f"[align] {len(common)} common clips; dropped {dropped} not present in all three sources"
        )

    def idx_of(ids: np.ndarray) -> dict[str, int]:
        return {cid: i for i, cid in enumerate(ids)}

    fi, ti, bi = idx_of(f_ids), idx_of(tgt_ids), idx_of(base_ids)
    fsel = np.array([fi[c] for c in common])
    tsel = np.array([ti[c] for c in common])
    bsel = np.array([bi[c] for c in common])

    out: dict[str, Any] = {
        "clip_ids": np.asarray(common),
        "families": feats["families"][fsel],
        "splits": feats["splits"][fsel],
        "global": feats["global"][fsel],
        "seq": feats["seq"][fsel] if feats.get("seq") is not None else None,
        "targets": {k: v[tsel] for k, v in targets.items()},
        "baseline": {k: v[bsel] for k, v in baseline.items()},
    }
    return out


# ------------------------------------------------------------------------- #
# Cross-validation splitters
# ------------------------------------------------------------------------- #
def within_family_folds(
    clip_ids: np.ndarray, families: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-1-of-5-out: fold f holds out the f-th instance of every family.

    Train and test SHARE families (siblings), so this measures instance-level
    decodability given the family is known.
    """
    by_fam: dict[str, list[int]] = {}
    for i, (cid, fam) in enumerate(zip(clip_ids, families)):
        by_fam.setdefault(fam, []).append(i)
    for fam in by_fam:
        by_fam[fam].sort(key=lambda i: clip_ids[i])  # stable position by clip_id
    n_folds = max(len(v) for v in by_fam.values())
    folds = []
    for f in range(n_folds):
        test = [v[f] for v in by_fam.values() if len(v) > f]
        test_set = set(test)
        train = [i for i in range(len(clip_ids)) if i not in test_set]
        folds.append((np.array(train), np.array(test)))
    return folds


def cross_family_folds(
    families: np.ndarray, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold by family: whole families held out (the OOD-relevant test)."""
    from sklearn.model_selection import GroupKFold  # noqa: PLC0415

    n_groups = len(set(families))
    n_splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    x = np.zeros((len(families), 1))
    return [(tr, te) for tr, te in gkf.split(x, groups=families)]


# ------------------------------------------------------------------------- #
# Per-fold piece processors (fit on TRAIN only)
# ------------------------------------------------------------------------- #
@dataclass
class PieceProc:
    """A fitted (train-only) transform for one feature piece."""

    scaler: Any
    pca: Any | None

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = self.scaler.transform(x)
        if self.pca is not None:
            x = self.pca.transform(x)
        return x.astype(np.float32)


def fit_piece(x_train: np.ndarray, *, pca_k: int | None) -> PieceProc:
    from sklearn.decomposition import PCA  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    scaler = StandardScaler(with_mean=True, with_std=True).fit(
        x_train
    )  # subtracts train feature-mean
    pca = None
    if pca_k is not None:
        k = int(min(pca_k, x_train.shape[1], max(1, x_train.shape[0] - 1)))
        pca = PCA(n_components=k, svd_solver="auto", random_state=0).fit(scaler.transform(x_train))
    return PieceProc(scaler=scaler, pca=pca)


def build_piece_matrices(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Raw (pre-processing) matrices for each logical feature piece."""
    base = data["baseline"]
    pieces: dict[str, np.ndarray] = {}
    pieces["reasoning"] = data["global"]
    ff = [base[k] for k in ("first_dinov2_cls", "first_siglip_img") if k in base]
    if ff:
        pieces["first"] = np.concatenate([f.reshape(len(f), -1) for f in ff], axis=1)
    if "prompt_siglip_txt" in base:
        pieces["prompt"] = base["prompt_siglip_txt"].reshape(len(base["prompt_siglip_txt"]), -1)
    return pieces


CONDITIONS: dict[str, list[str]] = {
    "mean": [],  # chance floor: predict train Y-mean
    "prompt": ["prompt"],
    "first_frame": ["first"],
    "first+prompt": ["first", "prompt"],  # THE baseline
    "reasoning": ["reasoning"],
    "reasoning+first+prompt": ["reasoning", "first", "prompt"],  # THE incremental test
}
BASELINE_COND = "first+prompt"
INCREMENTAL_COND = "reasoning+first+prompt"


# ------------------------------------------------------------------------- #
# Probes
# ------------------------------------------------------------------------- #
def ridge_fit_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import RidgeCV  # noqa: PLC0415

    if x_tr.shape[1] == 0:  # mean condition
        return np.repeat(y_tr.mean(axis=0, keepdims=True), len(x_te), axis=0)
    m = RidgeCV(alphas=RIDGE_ALPHAS, fit_intercept=True)
    m.fit(x_tr, y_tr)
    return m.predict(x_te)


def mlp_fit_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    hidden: int = 512,
    dropout: float = 0.3,
    max_epochs: int = 400,
    patience: int = 25,
    lr: float = 1e-3,
    seed: int = 0,
) -> np.ndarray:
    """1-hidden-layer MLP, dropout, early-stop on an inner 10% val split (train-only)."""
    import torch  # noqa: PLC0415

    if x_tr.shape[1] == 0:
        return np.repeat(y_tr.mean(axis=0, keepdims=True), len(x_te), axis=0)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # inner val split (from train only -> no leakage)
    n = len(x_tr)
    perm = rng.permutation(n)
    n_val = max(1, int(0.1 * n))
    vi, ti = perm[:n_val], perm[n_val:]

    y_mean = y_tr[ti].mean(axis=0, keepdims=True)  # center Y on inner-train
    Xt = torch.tensor(x_tr[ti], dtype=torch.float32, device=dev)
    Yt = torch.tensor(y_tr[ti] - y_mean, dtype=torch.float32, device=dev)
    Xv = torch.tensor(x_tr[vi], dtype=torch.float32, device=dev)
    Yv = torch.tensor(y_tr[vi] - y_mean, dtype=torch.float32, device=dev)
    Xe = torch.tensor(x_te, dtype=torch.float32, device=dev)

    net = torch.nn.Sequential(
        torch.nn.Linear(x_tr.shape[1], hidden),
        torch.nn.GELU(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden, y_tr.shape[1]),
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.MSELoss()

    best_val, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        net.train()
        opt.zero_grad()
        loss = lossf(net(Xt), Yt)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            v = lossf(net(Xv), Yv).item()
        if v < best_val - 1e-6:
            best_val, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(Xe).cpu().numpy() + y_mean
    return pred.astype(np.float32)


PROBES: dict[str, Callable[..., np.ndarray]] = {"ridge": ridge_fit_predict, "mlp": mlp_fit_predict}


# ------------------------------------------------------------------------- #
# OOF prediction driver
# ------------------------------------------------------------------------- #
def oof_predict(
    pieces_raw: dict[str, np.ndarray],
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    condition: str,
    probe: str,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Out-of-fold predictions for a (condition, probe) on target y.

    Per fold: fit piece processors on TRAIN rows, transform train+test, assemble
    the condition's X, fit the probe, predict test into the OOF array. Also
    returns per-fold metrics (for paired Δ significance).
    """
    n = len(y)
    oof = np.zeros_like(y, dtype=np.float32)
    filled = np.zeros(n, dtype=bool)
    per_fold: list[dict[str, float]] = []
    piece_names = CONDITIONS[condition]

    for tr, te in folds:
        procs: dict[str, PieceProc] = {}
        Xtr_parts, Xte_parts = [], []
        for pn in piece_names:
            raw = pieces_raw[pn]
            procs[pn] = fit_piece(raw[tr], pca_k=(GLOBAL_PCA_K if pn == "reasoning" else None))
            Xtr_parts.append(procs[pn].transform(raw[tr]))
            Xte_parts.append(procs[pn].transform(raw[te]))
        Xtr = np.concatenate(Xtr_parts, axis=1) if Xtr_parts else np.zeros((len(tr), 0), np.float32)
        Xte = np.concatenate(Xte_parts, axis=1) if Xte_parts else np.zeros((len(te), 0), np.float32)
        pred = PROBES[probe](Xtr, y[tr], Xte)
        oof[te] = pred
        filled[te] = True
        per_fold.append(metric_block(pred, y[te]))
    assert filled.all(), "some clips never appeared in a test fold"
    return oof, per_fold


# ------------------------------------------------------------------------- #
# Metrics
# ------------------------------------------------------------------------- #
def _l2n(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)


def row_cosine(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.sum(_l2n(pred) * _l2n(true), axis=1)))


def r2_multi(pred: np.ndarray, true: np.ndarray) -> float:
    from sklearn.metrics import r2_score  # noqa: PLC0415

    return float(r2_score(true, pred, multioutput="uniform_average"))


def retrieval(
    pred: np.ndarray, true: np.ndarray, ks: tuple[int, ...] = RETRIEVAL_KS
) -> dict[str, float]:
    """Top-k retrieval of the matching true target among the candidate pool."""
    n = len(pred)
    out = {f"top{k}": float("nan") for k in ks}
    if n < 2:
        return out
    sim = _l2n(pred) @ _l2n(true).T  # [n, n]
    order = np.argsort(-sim, axis=1)
    for k in ks:
        kk = min(k, n)
        hit = np.array([i in order[i, :kk] for i in range(n)])
        out[f"top{k}"] = float(hit.mean())
    return out


def metric_block(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    d = {"cosine": row_cosine(pred, true), "r2": r2_multi(pred, true), "n": int(len(pred))}
    d.update(retrieval(pred, true))
    return d


def metrics_by_split(
    pred: np.ndarray, true: np.ndarray, splits: np.ndarray
) -> dict[str, dict[str, float]]:
    """Pooled OOF metrics overall + per dataset split (ID / OOD). Retrieval pool = the split."""
    out = {"all": metric_block(pred, true)}
    for s in ("In-Domain_50", "Out-of-Domain_50"):
        m = splits == s
        if m.sum() >= 2:
            out[s] = metric_block(pred[m], true[m])
    return out


def paired_delta(
    per_fold_a: list[dict[str, float]], per_fold_b: list[dict[str, float]], key: str
) -> dict[str, float]:
    """Paired (per-fold) Δ = a − b for one metric, with SE across folds."""
    da = np.array([f[key] for f in per_fold_a], dtype=float)
    db = np.array([f[key] for f in per_fold_b], dtype=float)
    diff = da - db
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
    return {"delta": mean, "se": se, "significant": bool(np.isfinite(se) and mean > 2 * se)}


# ------------------------------------------------------------------------- #
# Matched vs mismatched control
# ------------------------------------------------------------------------- #
def within_family_derangement(families: np.ndarray, seed: int) -> np.ndarray:
    """Permutation mapping each index to a DIFFERENT same-family sibling (no fixed points)."""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(families))
    by_fam: dict[str, list[int]] = {}
    for i, f in enumerate(families):
        by_fam.setdefault(f, []).append(i)
    for idxs in by_fam.values():
        if len(idxs) < 2:
            continue  # size-1 family: unavoidable fixed point
        for _ in range(100):
            shuf = rng.permutation(idxs)
            if all(a != b for a, b in zip(idxs, shuf)):
                for a, b in zip(idxs, shuf):
                    perm[a] = b
                break
    return perm


def matched_mismatched_control(
    pieces_raw: dict[str, np.ndarray],
    y: np.ndarray,
    families: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """matched >> mismatched  =>  reasoning encodes INSTANCE-specific target structure.

    Mismatched = reapply a within-family derangement to Y (consistently for train
    AND test), so the probe is asked to map clip i's reasoning to a sibling's
    target. If only family-level info is present, matched ≈ mismatched.
    """
    oof_m, _ = oof_predict(pieces_raw, y, folds, INCREMENTAL_COND, "ridge")
    matched = metric_block(oof_m, y)
    mis_runs = []
    for s in seeds:
        perm = within_family_derangement(families, s)
        y_mis = y[perm]
        oof_mis, _ = oof_predict(pieces_raw, y_mis, folds, INCREMENTAL_COND, "ridge")
        mis_runs.append(metric_block(oof_mis, y_mis))
    mismatched = {
        k: float(np.mean([r[k] for r in mis_runs])) for k in ("cosine", "r2", "top1", "top5")
    }
    return {
        "matched": matched,
        "mismatched": mismatched,
        "gap_cosine": matched["cosine"] - mismatched["cosine"],
        "gap_r2": matched["r2"] - mismatched["r2"],
    }


# ------------------------------------------------------------------------- #
# Sequential probe (global vs sequential)
# ------------------------------------------------------------------------- #
def _fit_token_pca(seq_train: np.ndarray, k: int, seed: int = 0) -> Any:
    """Train-fit PCA over the token dim (subsample tokens to bound memory)."""
    from sklearn.decomposition import PCA  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    flat = seq_train.reshape(-1, seq_train.shape[-1]).astype(np.float32)
    if len(flat) > 20000:
        flat = flat[rng.choice(len(flat), 20000, replace=False)]
    k = int(min(k, flat.shape[1], max(1, len(flat) - 1)))
    return PCA(n_components=k, svd_solver="randomized", random_state=seed).fit(flat)


def seq_transformer_fit_predict(
    seq_tr: np.ndarray,
    first_tr: np.ndarray,
    y_tr: np.ndarray,
    seq_te: np.ndarray,
    first_te: np.ndarray,
    *,
    hidden: int = 256,
    layers: int = 2,
    heads: int = 4,
    max_epochs: int = 500,
    patience: int = 40,
    lr: float = 1e-3,
    seed: int = 0,
) -> np.ndarray:
    """K query tokens cross-attend over reasoning tokens (+first-frame memory
    token) -> predict [K, d] trajectory. y_tr: [n, K, d]. Returns [m, K, d].

    A learned per-position embedding is ADDED to the reasoning memory tokens:
    TransformerDecoder cross-attention is a softmax over the memory SET and is
    otherwise permutation-invariant, so without it token ORDER is provably
    unusable and the head can never detect sequential structure. Whether order is
    actually used is tested by the caller's slot-shuffle ablation."""
    import torch  # noqa: PLC0415

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n, S, _ = seq_tr.shape
    K, d_out = y_tr.shape[1], y_tr.shape[2]

    # token-dim reduction (train-fit) + first-frame projection input dim
    pca = _fit_token_pca(seq_tr, SEQ_TOKEN_PCA_K, seed)
    d_tok = pca.n_components_

    def proj_seq(a: np.ndarray) -> np.ndarray:
        return pca.transform(a.reshape(-1, a.shape[-1]).astype(np.float32)).reshape(
            a.shape[0], a.shape[1], d_tok
        )

    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    fsc = StandardScaler().fit(first_tr)
    y_mean = y_tr.mean(axis=0, keepdims=True)  # [1,K,d]

    # inner val split
    perm = rng.permutation(n)
    n_val = max(1, int(0.1 * n))
    vi, ti = perm[:n_val], perm[n_val:]

    def to_t(a: np.ndarray) -> "torch.Tensor":
        return torch.tensor(a, dtype=torch.float32, device=dev)

    Xs_t, Xs_v = to_t(proj_seq(seq_tr[ti])), to_t(proj_seq(seq_tr[vi]))
    Xf_t, Xf_v = to_t(fsc.transform(first_tr[ti])), to_t(fsc.transform(first_tr[vi]))
    Yt = to_t((y_tr[ti] - y_mean))
    Yv = to_t((y_tr[vi] - y_mean))

    class SeqHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = torch.nn.Linear(d_tok, hidden)
            self.ff = torch.nn.Linear(first_tr.shape[1], hidden)
            self.pos = torch.nn.Parameter(torch.randn(S, hidden) * 0.02)  # per-position
            self.q = torch.nn.Parameter(torch.randn(K, hidden) * 0.02)
            dec = torch.nn.TransformerDecoderLayer(
                hidden, heads, hidden * 2, dropout=0.1, batch_first=True
            )
            self.dec = torch.nn.TransformerDecoder(dec, layers)
            self.out = torch.nn.Linear(hidden, d_out)

        def forward(self, xs: "torch.Tensor", xf: "torch.Tensor") -> "torch.Tensor":
            tok = self.tok(xs) + self.pos.unsqueeze(0)[:, : xs.shape[1], :]  # add position
            mem = torch.cat([tok, self.ff(xf).unsqueeze(1)], dim=1)  # [B, S+1, h]
            q = self.q.unsqueeze(0).expand(xs.shape[0], -1, -1)  # [B, K, h]
            return self.out(self.dec(q, mem))  # [B, K, d_out]

    net = SeqHead().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    bs = 64
    for _ in range(max_epochs):
        net.train()
        order = torch.randperm(len(ti), device=dev)
        for b in range(0, len(ti), bs):
            sel = order[b : b + bs]
            opt.zero_grad()
            loss = lossf(net(Xs_t[sel], Xf_t[sel]), Yt[sel])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = lossf(net(Xs_v, Xf_v), Yv).item()
        if v < best - 1e-6:
            best, bad, best_state = (
                v,
                0,
                {k: t.detach().clone() for k, t in net.state_dict().items()},
            )
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(to_t(proj_seq(seq_te)), to_t(fsc.transform(first_te))).cpu().numpy()
    return pred + y_mean


def per_frame_cosine(pred: np.ndarray, true: np.ndarray) -> list[float]:
    """[N,K,d],[N,K,d] -> mean row-cosine per frame k."""
    return [row_cosine(pred[:, k], true[:, k]) for k in range(pred.shape[1])]


def _shuffle_seq_tokens(seq: np.ndarray, seed: int = 0) -> np.ndarray:
    """Independently permute the token/slot (S) axis of EACH clip -> destroys order.

    Feeding the SAME transformer head both ordered and slot-shuffled reasoning is
    the estimator-matched order test: if per-frame cosine is unchanged by the
    shuffle, the head is not using token ORDER, so the structure is not sequential.
    A per-clip (not global) permutation prevents the learned positional embedding
    from simply relabelling positions.
    """
    rng = np.random.default_rng(seed)
    out = np.empty_like(seq)
    S = seq.shape[1]
    for i in range(seq.shape[0]):
        out[i] = seq[i, rng.permutation(S)]
    return out


def sequential_battery(
    data: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray]],
    scheme: str,
) -> dict[str, Any] | None:
    """GLOBAL vs SEQUENTIAL on the trajectory target.

    Compares per-frame cosine of:
      * first-frame baseline (Ridge: first -> each frame)
      * global-multiframe    (Ridge: pooled reasoning + first -> flat [K*d])
      * sequential           (transformer: reasoning tokens + first -> [K,d])
      * sequential-shuffled  (SAME transformer, per-clip slot-shuffled reasoning)

    The DECISIVE, estimator-matched test is sequential vs sequential-shuffled: both
    use the identical head, so a gap isolates token-ORDER sensitivity from
    estimator class. (sequential vs global-multiframe is estimator-confounded
    — transformer vs linear Ridge — and kept only for context.)
    """
    traj = data["targets"].get("traj_dinov2_cls")
    if traj is None:
        print("[seq] no traj_dinov2_cls target -> skipping sequential battery")
        return None
    if data.get("seq") is None:
        print("[seq] no seq features built (pass --build-seq) -> skipping sequential battery")
        return None
    traj = traj.astype(np.float32)
    n, K, d = traj.shape
    first = build_piece_matrices(data)["first"]
    seq = data["seq"].astype(np.float32)
    seq_shuf = _shuffle_seq_tokens(seq)
    reason_pool = data["global"]

    oof_base = np.zeros_like(traj)
    oof_glob = np.zeros_like(traj)
    oof_seq = np.zeros_like(traj)
    oof_seq_shuf = np.zeros_like(traj)
    for tr, te in folds:
        # first-frame baseline: Ridge first -> [K*d]
        pf = fit_piece(first[tr], pca_k=None)
        base_pred = ridge_fit_predict(
            pf.transform(first[tr]), traj[tr].reshape(len(tr), -1), pf.transform(first[te])
        )
        oof_base[te] = base_pred.reshape(len(te), K, d)
        # global-multiframe: Ridge (pooled reasoning + first) -> [K*d]
        pr = fit_piece(reason_pool[tr], pca_k=GLOBAL_PCA_K)
        Xtr = np.concatenate([pr.transform(reason_pool[tr]), pf.transform(first[tr])], axis=1)
        Xte = np.concatenate([pr.transform(reason_pool[te]), pf.transform(first[te])], axis=1)
        glob_pred = ridge_fit_predict(Xtr, traj[tr].reshape(len(tr), -1), Xte)
        oof_glob[te] = glob_pred.reshape(len(te), K, d)
        # sequential transformer (ordered) + the SAME head on slot-shuffled input
        oof_seq[te] = seq_transformer_fit_predict(seq[tr], first[tr], traj[tr], seq[te], first[te])
        oof_seq_shuf[te] = seq_transformer_fit_predict(
            seq_shuf[tr], first[tr], traj[tr], seq_shuf[te], first[te]
        )

    pfc_base = per_frame_cosine(oof_base, traj)
    pfc_glob = per_frame_cosine(oof_glob, traj)
    pfc_seq = per_frame_cosine(oof_seq, traj)
    pfc_seq_shuf = per_frame_cosine(oof_seq_shuf, traj)
    mid = slice(1, K - 1) if K > 2 else slice(0, K)
    seq_vs_glob_mid = float(np.mean(np.array(pfc_seq)[mid]) - np.mean(np.array(pfc_glob)[mid]))
    seq_vs_shuf = float(np.mean(pfc_seq) - np.mean(pfc_seq_shuf))
    seq_vs_shuf_mid = float(np.mean(np.array(pfc_seq)[mid]) - np.mean(np.array(pfc_seq_shuf)[mid]))
    return {
        "scheme": scheme,
        "K": K,
        "per_frame_cosine": {
            "first_baseline": pfc_base,
            "global_multiframe": pfc_glob,
            "sequential": pfc_seq,
            "sequential_shuffled": pfc_seq_shuf,
        },
        "mean_cosine": {
            "first_baseline": float(np.mean(pfc_base)),
            "global_multiframe": float(np.mean(pfc_glob)),
            "sequential": float(np.mean(pfc_seq)),
            "sequential_shuffled": float(np.mean(pfc_seq_shuf)),
        },
        "incremental_over_first": {
            "global_multiframe": float(np.mean(pfc_glob) - np.mean(pfc_base)),
            "sequential": float(np.mean(pfc_seq) - np.mean(pfc_base)),
        },
        # context only (estimator-confounded):
        "sequential_minus_global_midframes": seq_vs_glob_mid,
        # DECISIVE (estimator-matched order test):
        "sequential_minus_shuffled": seq_vs_shuf,
        "sequential_minus_shuffled_midframes": seq_vs_shuf_mid,
    }


# ------------------------------------------------------------------------- #
# Global-probe battery (all conditions x probes, one target/scheme)
# ------------------------------------------------------------------------- #
def global_battery(
    pieces_raw: dict[str, np.ndarray],
    y: np.ndarray,
    splits: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    mlp_conditions: tuple[str, ...] = (BASELINE_COND, "reasoning", INCREMENTAL_COND),
) -> dict[str, Any]:
    """Run all conditions (Ridge) + selected conditions (MLP); pooled + per-split
    metrics + per-fold blocks; incremental Δ vs baseline."""
    res: dict[str, Any] = {"conditions": {}}
    perfold: dict[tuple[str, str], list[dict[str, float]]] = {}

    for cond in CONDITIONS:
        oof, pf = oof_predict(pieces_raw, y, folds, cond, "ridge")
        res["conditions"][f"ridge/{cond}"] = metrics_by_split(oof, y, splits)
        perfold[("ridge", cond)] = pf
    for cond in mlp_conditions:
        oof, pf = oof_predict(pieces_raw, y, folds, cond, "mlp")
        res["conditions"][f"mlp/{cond}"] = metrics_by_split(oof, y, splits)
        perfold[("mlp", cond)] = pf

    # incremental Δ = (reasoning+baseline) − baseline, paired across folds
    res["incremental"] = {}
    for probe in ("ridge", "mlp"):
        if (probe, INCREMENTAL_COND) in perfold and (probe, BASELINE_COND) in perfold:
            res["incremental"][probe] = {
                m: paired_delta(
                    perfold[(probe, INCREMENTAL_COND)], perfold[(probe, BASELINE_COND)], m
                )
                for m in ("cosine", "r2", "top1", "top5")
            }
    # also: reasoning-only vs mean (absolute decodability sanity)
    res["reasoning_vs_mean"] = {
        m: paired_delta(perfold[("ridge", "reasoning")], perfold[("ridge", "mean")], m)
        for m in ("cosine", "r2", "top1", "top5")
    }
    return res


# ------------------------------------------------------------------------- #
# Decision logic + report
# ------------------------------------------------------------------------- #
def decide(results: dict[str, Any]) -> dict[str, Any]:
    """Populate the DECISION TABLE from the computed numbers.

    Headline uses the PRIMARY target (whichever primary resolved — normally
    final_dinov2_cls, else the first available), CROSS-FAMILY scheme (honest
    generalization), and R²/retrieval Δ (cosine is inflated by embedding
    anisotropy, so it is reported but not decisive).
    """
    # pick the primary target actually present (run() records it); fall back safely.
    prim = results.get("meta", {}).get("primary_target") or "final_dinov2_cls"
    if prim not in results.get("global", {}):
        avail = sorted(results.get("global", {}))
        prim = avail[0] if avail else prim
    xf = results["global"].get(prim, {}).get("cross_family")
    wf = results["global"].get(prim, {}).get("within_family")
    verdict: dict[str, Any] = {"primary_target": prim}

    def adds(inc: dict[str, Any]) -> bool:
        # "adds signal" if either R² or top1 Δ is positive & significant.
        return bool(inc["r2"]["significant"] or inc["top1"]["significant"])

    inc_xf = xf["incremental"]["ridge"] if xf else None
    inc_wf = wf["incremental"]["ridge"] if wf else None
    xf_adds = adds(inc_xf) if inc_xf else False
    wf_adds = adds(inc_wf) if inc_wf else False

    # global vs sequential (trajectory, cross-family scheme preferred). The
    # DECISIVE, estimator-matched signal is ordered-vs-slot-shuffled (same head);
    # sequential-minus-global is estimator-confounded and NOT used for the verdict.
    seqinfo = results.get("sequential", {}).get("cross_family") or results.get(
        "sequential", {}
    ).get("within_family")
    seq_gt_global = bool(seqinfo and seqinfo.get("sequential_minus_shuffled_midframes", -1.0) > 0.01)

    ctrl = results.get("control", {}).get("cross_family") or {}
    instance_specific = bool(
        ctrl and (ctrl.get("gap_r2", 0) > 0.01 or ctrl.get("gap_cosine", 0) > 0.01)
    )

    if not xf_adds and not wf_adds:
        verdict["decision"] = "NO_SIGNAL"
        verdict["recommendation"] = (
            "Frozen reasoning adds nothing decodable over first-frame+prompt (Δ≈0 in both "
            "within- and cross-family). It lacks non-redundant SOLUTION structure -> change "
            "cache extraction (prompt / tap layers / stage) or ABANDON. DO NOT build FiLM."
        )
    elif wf_adds and not xf_adds:
        verdict["decision"] = "WITHIN_ONLY"
        verdict["recommendation"] = (
            "Reasoning is decodable WITHIN family but NOT across families -> it will not "
            "generalize (OOD). Fix the representation/extraction for cross-family transfer "
            "before committing architecture; a family-specialized head is a dead end."
        )
    elif seq_gt_global:
        verdict["decision"] = "SIGNAL_SEQUENTIAL"
        verdict["recommendation"] = (
            "Reasoning adds decodable signal AND it is SEQUENTIAL (ordered reasoning beats "
            "the SAME head on slot-shuffled reasoning by >0.01 mid-frame cosine -> token "
            "ORDER carries signal) -> condition via CROSS-ATTENTION over tokens; do NOT "
            "pool. FiLM/adaLN would discard the signal."
        )
    else:
        verdict["decision"] = "SIGNAL_GLOBAL"
        verdict["recommendation"] = (
            "Reasoning adds decodable signal and it is GLOBAL (pooled is as good as "
            "token-level) -> FiLM/adaLN conditioning is justified and sufficient."
        )
    verdict["flags"] = {
        "cross_family_adds": xf_adds,
        "within_family_adds": wf_adds,
        "sequential_gt_global": seq_gt_global,
        "instance_specific_control": instance_specific,
    }
    return verdict


def _fmt(x: float) -> str:
    return "nan" if (x is None or (isinstance(x, float) and not np.isfinite(x))) else f"{x:+.4f}"


def _cell(m: dict[str, float] | None, key: str) -> str:
    if not m or key not in m:
        return "—"
    v = m[key]
    return "nan" if not np.isfinite(v) else f"{v:.4f}"


def write_report(results: dict[str, Any], verdict: dict[str, Any], out_dir: Path) -> None:
    L: list[str] = []
    L.append("# VLM reasoning-cache decodability probe")
    L.append("")
    L.append(
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  |  N clips: {results['meta']['n_clips']}  |  families: {results['meta']['n_families']}"
    )
    L.append("")
    L.append("**Question.** Does the frozen VLM reasoning cache decodably encode TARGET video")
    L.append("structure *incrementally* over the first-frame+prompt the generator already has,")
    L.append("and is that structure GLOBAL or SEQUENTIAL?")
    L.append("")
    L.append("**Headline metric.** Δ = metric(reasoning+first+prompt) − metric(first+prompt).")
    L.append(
        "Cosine is reported but is inflated by embedding anisotropy; **R² and retrieval top-1**"
    )
    L.append("are the discriminating metrics. Cross-family (GroupKFold by family) is the honest")
    L.append("generalization number; within-family is the easier instance-level test.")
    L.append("")

    # ---- DECISION TABLE ----
    L.append("## DECISION TABLE")
    L.append("")
    L.append(f"**DECISION: `{verdict['decision']}`**")
    L.append("")
    L.append(f"> {verdict['recommendation']}")
    L.append("")
    L.append("| criterion | value | met? |")
    L.append("| --- | --- | --- |")
    f = verdict["flags"]
    L.append(
        f"| reasoning adds signal cross-family (Δ R²/top1 sig.) | {f['cross_family_adds']} | {'yes' if f['cross_family_adds'] else 'no'} |"
    )
    L.append(
        f"| reasoning adds signal within-family | {f['within_family_adds']} | {'yes' if f['within_family_adds'] else 'no'} |"
    )
    L.append(
        f"| sequential > global (mid-frame cosine) | {f['sequential_gt_global']} | {'yes' if f['sequential_gt_global'] else 'no'} |"
    )
    L.append(
        f"| matched > mismatched (instance-specific) | {f['instance_specific_control']} | {'yes' if f['instance_specific_control'] else 'no'} |"
    )
    L.append("")
    L.append("Decision rules:")
    L.append(
        "- no signal (both splits) -> lacks non-redundant solution structure -> change extraction or ABANDON; DO NOT build FiLM."
    )
    L.append("- signal + GLOBAL -> FiLM/adaLN justified.")
    L.append("- signal + SEQUENTIAL/SPATIAL -> cross-attention, no pooling.")
    L.append("- within-family only -> won't generalize (OOD).")
    L.append("")

    # ---- incremental headline table ----
    prim = verdict["primary_target"]
    L.append(f"## Incremental Δ — primary target `{prim}`")
    L.append("")
    for scheme in ("within_family", "cross_family"):
        blk = results["global"].get(prim, {}).get(scheme)
        if not blk:
            continue
        L.append(f"### {scheme}")
        L.append("")
        L.append(
            "| probe | metric | baseline (first+prompt) | reasoning+baseline | Δ | ±SE | sig |"
        )
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for probe in ("ridge", "mlp"):
            inc = blk.get("incremental", {}).get(probe)
            if not inc:
                continue
            base = blk["conditions"].get(f"{probe}/{BASELINE_COND}", {}).get("all", {})
            full = blk["conditions"].get(f"{probe}/{INCREMENTAL_COND}", {}).get("all", {})
            for m in ("r2", "top1", "cosine"):
                L.append(
                    f"| {probe} | {m} | {_cell(base, m)} | {_cell(full, m)} | "
                    f"{_fmt(inc[m]['delta'])} | {_fmt(inc[m]['se'])} | {'*' if inc[m]['significant'] else ''} |"
                )
        L.append("")

    # ---- per-condition, per-split table (Ridge, primary) ----
    L.append(f"## All conditions (Ridge, `{prim}`, pooled OOF)")
    L.append("")
    for scheme in ("within_family", "cross_family"):
        blk = results["global"].get(prim, {}).get(scheme)
        if not blk:
            continue
        L.append(f"### {scheme}")
        L.append("")
        L.append("| condition | split | cosine | R² | top1 | top5 | n |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for cond in CONDITIONS:
            byspl = blk["conditions"].get(f"ridge/{cond}", {})
            for spl in ("all", "In-Domain_50", "Out-of-Domain_50"):
                m = byspl.get(spl)
                if not m:
                    continue
                L.append(
                    f"| {cond} | {spl} | {_cell(m, 'cosine')} | {_cell(m, 'r2')} | "
                    f"{_cell(m, 'top1')} | {_cell(m, 'top5')} | {m.get('n', '—')} |"
                )
        L.append("")

    # ---- secondary target ----
    sec = "final_siglip_img"
    if sec in results["global"]:
        L.append(f"## Secondary target `{sec}` — incremental Δ (Ridge)")
        L.append("")
        L.append("| scheme | metric | baseline | reasoning+baseline | Δ | sig |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for scheme in ("within_family", "cross_family"):
            blk = results["global"][sec].get(scheme)
            if not blk:
                continue
            inc = blk.get("incremental", {}).get("ridge", {})
            base = blk["conditions"].get(f"ridge/{BASELINE_COND}", {}).get("all", {})
            full = blk["conditions"].get(f"ridge/{INCREMENTAL_COND}", {}).get("all", {})
            for m in ("r2", "top1"):
                if m in inc:
                    L.append(
                        f"| {scheme} | {m} | {_cell(base, m)} | {_cell(full, m)} | {_fmt(inc[m]['delta'])} | {'*' if inc[m]['significant'] else ''} |"
                    )
        L.append("")

    # ---- matched / mismatched control ----
    if results.get("control"):
        L.append("## Matched vs mismatched control (instance-specificity)")
        L.append("")
        L.append("Mismatched = within-family derangement of targets. matched >> mismatched means")
        L.append("reasoning encodes instance-specific (not just family-level) target structure.")
        L.append("")
        L.append("| scheme | metric | matched | mismatched | gap |")
        L.append("| --- | --- | --- | --- | --- |")
        for scheme in ("within_family", "cross_family"):
            c = results["control"].get(scheme)
            if not c:
                continue
            for m, gk in (("cosine", "gap_cosine"), ("r2", "gap_r2")):
                L.append(
                    f"| {scheme} | {m} | {_cell(c['matched'], m)} | {_cell(c['mismatched'], m)} | {_fmt(c[gk])} |"
                )
        L.append("")

    # ---- sequential vs global ----
    if results.get("sequential"):
        L.append("## Global vs sequential (trajectory target)")
        L.append("")
        L.append("The DECISIVE, estimator-matched test is **sequential − shuffled** (the SAME head on")
        L.append("ordered vs per-clip slot-shuffled reasoning): a positive mid-frame gap means token")
        L.append("ORDER carries decodable structure => sequential. The **sequential − global** column")
        L.append("is estimator-confounded (transformer vs linear Ridge) and shown for context only.")
        L.append("")
        for scheme in ("within_family", "cross_family"):
            s = results["sequential"].get(scheme)
            if not s:
                continue
            L.append(f"### {scheme} (K={s['K']})")
            L.append("")
            L.append("| predictor | mean cos | Δ over first-frame |")
            L.append("| --- | --- | --- |")
            L.append(f"| first-frame baseline | {s['mean_cosine']['first_baseline']:.4f} | — |")
            L.append(
                f"| global-multiframe | {s['mean_cosine']['global_multiframe']:.4f} | {_fmt(s['incremental_over_first']['global_multiframe'])} |"
            )
            L.append(
                f"| sequential (transformer) | {s['mean_cosine']['sequential']:.4f} | {_fmt(s['incremental_over_first']['sequential'])} |"
            )
            L.append(
                f"| sequential-shuffled (same head) | {s['mean_cosine']['sequential_shuffled']:.4f} | — |"
            )
            L.append("")
            L.append(
                f"**sequential − shuffled (mid-frames): {_fmt(s.get('sequential_minus_shuffled_midframes'))}** "
                f"(decisive)  |  sequential − global (mid-frames): {_fmt(s['sequential_minus_global_midframes'])} (context)"
            )
            L.append("")
            pf = s["per_frame_cosine"]
            L.append("| frame | first | global | sequential | seq-shuffled |")
            L.append("| --- | --- | --- | --- | --- |")
            for k in range(s["K"]):
                L.append(
                    f"| {k} | {pf['first_baseline'][k]:.4f} | {pf['global_multiframe'][k]:.4f} | "
                    f"{pf['sequential'][k]:.4f} | {pf['sequential_shuffled'][k]:.4f} |"
                )
            L.append("")

    (out_dir / "report.md").write_text("\n".join(L))
    print(f"[report] wrote {out_dir / 'report.md'}")


# ------------------------------------------------------------------------- #
# Orchestration
# ------------------------------------------------------------------------- #
def run(data: dict[str, Any], *, do_seq: bool) -> dict[str, Any]:
    families = data["families"]
    splits = data["splits"]
    clip_ids = data["clip_ids"]
    pieces_raw = build_piece_matrices(data)

    folds_map = {
        "within_family": within_family_folds(clip_ids, families),
        "cross_family": cross_family_folds(families),
    }
    print(f"[cv] within_family folds: {[len(te) for _, te in folds_map['within_family']]}")
    print(f"[cv] cross_family folds:  {[len(te) for _, te in folds_map['cross_family']]}")

    results: dict[str, Any] = {
        "meta": {
            "n_clips": int(len(clip_ids)),
            "n_families": int(len(set(families))),
            "splits_count": {s: int((splits == s).sum()) for s in sorted(set(splits))},
            "reasoning_global_dim": int(data["global"].shape[1]),
            "pieces": {k: list(v.shape) for k, v in pieces_raw.items()},
            "config": {
                "global_pca_k": GLOBAL_PCA_K,
                "seq_token_pca_k": SEQ_TOKEN_PCA_K,
                "ridge_alphas": list(RIDGE_ALPHAS),
            },
        },
        "global": {},
        "control": {},
        "sequential": {},
    }

    targets_to_run = [t for t in ("final_dinov2_cls", "final_siglip_img") if t in data["targets"]]
    if not targets_to_run:
        raise RuntimeError(f"no usable target found in targets.npz; have {sorted(data['targets'])}")

    # the primary is final_dinov2_cls when present, else the first resolved target.
    primary = "final_dinov2_cls" if "final_dinov2_cls" in data["targets"] else targets_to_run[0]
    results["meta"]["primary_target"] = primary

    for tgt in targets_to_run:
        y = data["targets"][tgt].astype(np.float32)
        y = y.reshape(len(y), -1)
        results["global"][tgt] = {}
        for scheme, folds in folds_map.items():
            print(f"[global] target={tgt} scheme={scheme} ...")
            results["global"][tgt][scheme] = global_battery(pieces_raw, y, splits, folds)

    # control on the primary target (guarded: only index a target that resolved)
    yp = data["targets"][primary].astype(np.float32)
    yp = yp.reshape(len(yp), -1)
    for scheme, folds in folds_map.items():
        print(f"[control] scheme={scheme} (target={primary}) ...")
        results["control"][scheme] = matched_mismatched_control(pieces_raw, yp, families, folds)

    # sequential battery
    if do_seq:
        for scheme, folds in folds_map.items():
            print(f"[seq] scheme={scheme} ...")
            s = sequential_battery(data, folds, scheme)
            if s:
                results["sequential"][scheme] = s

    return results


def _to_jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _assert_self_test(results: dict[str, Any], verdict: dict[str, Any], *, do_seq: bool) -> None:
    """Hard gate for --self-test: turn the fabricated planted signal into pass/fail.

    The synthetic data has a KNOWN incremental (instance-level) AND sequential
    (token-order) signal, so a correct probe MUST detect both. Any failure exits
    non-zero so the self-test is a real regression gate, not a print.
    """
    prim = verdict["primary_target"]
    failures: list[str] = []

    # 1. incremental decodability is real in BOTH schemes (Δr² > 0 & significant).
    for scheme in ("within_family", "cross_family"):
        blk = results["global"].get(prim, {}).get(scheme, {})
        inc = blk.get("incremental", {}).get("ridge")
        if not inc:
            failures.append(f"[{scheme}] missing incremental block for {prim}")
            continue
        if not (inc["r2"]["delta"] > 0):
            failures.append(f"[{scheme}] incremental Δr² not positive: {inc['r2']['delta']:+.4f}")
        if not inc["r2"]["significant"]:
            failures.append(f"[{scheme}] incremental Δr² not significant (Δ={inc['r2']['delta']:+.4f} ±{inc['r2']['se']:.4f})")

    # 2. matched >> mismatched (instance-specific, not family-only).
    for scheme in ("within_family", "cross_family"):
        c = results.get("control", {}).get(scheme)
        if not c:
            failures.append(f"[{scheme}] missing matched/mismatched control")
            continue
        if not (c["gap_r2"] > 0 or c["gap_cosine"] > 0):
            failures.append(f"[{scheme}] matched not > mismatched (gap_r2={c['gap_r2']:+.4f}, gap_cos={c['gap_cosine']:+.4f})")

    # 3. sequential: ordered beats first-frame baseline AND beats slot-shuffled
    #    (the estimator-matched order test) on the planted-sequential target.
    if do_seq:
        seqinfo = results.get("sequential", {}).get("cross_family") or results.get(
            "sequential", {}
        ).get("within_family")
        if not seqinfo:
            failures.append("sequential battery produced no result under --self-test")
        else:
            mc = seqinfo["mean_cosine"]
            if not (mc["sequential"] > mc["first_baseline"]):
                failures.append(
                    f"sequential ({mc['sequential']:.4f}) did not beat first-frame baseline ({mc['first_baseline']:.4f}) "
                    "-> seq head underfit"
                )
            smid = seqinfo.get("sequential_minus_shuffled_midframes", float("nan"))
            if not (np.isfinite(smid) and smid > 0):
                failures.append(
                    f"ordered did not beat slot-shuffled on mid-frames (Δ={smid:+.4f}) "
                    "-> token ORDER unusable; sequential structure not detected"
                )

    if failures:
        print("\n==== SELF-TEST: FAIL ====")
        for f in failures:
            print(f"  - {f}")
        print("The probe did not recover the planted signal; do NOT trust its verdicts.")
        sys.exit(1)
    print("\n==== SELF-TEST: PASS ==== (incremental, instance-specific, and sequential signals recovered)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt-base", default=DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", default=None, help="reasoning-cache root (default: data_io default)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--rebuild-features", action="store_true", help="rebuild features.npz from data_io"
    )
    ap.add_argument(
        "--build-seq",
        action="store_true",
        help="also build/load sequential token features (heavier)",
    )
    ap.add_argument(
        "--no-seq", action="store_true", help="skip the sequential (global-vs-sequential) battery"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="run on synthetic data with a planted signal (no PVC/data_io); "
        "forces the sequential battery on and hard-asserts the planted signal",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    # under --self-test the fabricated data always carries seq, so exercise the
    # sequential battery (unless explicitly suppressed) — otherwise the gate below
    # could never validate the sequential path.
    do_seq = (args.build_seq or args.self_test) and not args.no_seq

    if args.self_test:
        data = _self_test_data(out_dir)
    else:
        da = DataAccess(args.gt_base, args.cache_root)
        feats = build_or_load_features(
            da, out_dir, rebuild=args.rebuild_features, build_seq=args.build_seq
        )
        targets, baseline, tgt_ids, base_ids = load_targets_and_baseline(out_dir)
        data = align_all(feats, targets, baseline, tgt_ids, base_ids)

    results = run(data, do_seq=do_seq)
    verdict = decide(results)
    results["verdict"] = verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(_to_jsonable(results), indent=2))
    print(f"[results] wrote {out_dir / 'results.json'}")
    write_report(results, verdict, out_dir)

    print("\n==== SUMMARY ====")
    print(f"DECISION: {verdict['decision']}")
    print(verdict["recommendation"])
    prim = verdict["primary_target"]
    for scheme in ("within_family", "cross_family"):
        blk = results["global"].get(prim, {}).get(scheme, {})
        inc = blk.get("incremental", {}).get("ridge", {})
        if inc:
            print(
                f"  [{scheme}] Δr2={_fmt(inc['r2']['delta'])} (sig={inc['r2']['significant']})  "
                f"Δtop1={_fmt(inc['top1']['delta'])}  Δcos={_fmt(inc['cosine']['delta'])}"
            )

    if args.self_test:
        _assert_self_test(results, verdict, do_seq=do_seq)


# ------------------------------------------------------------------------- #
# Self-test: synthetic data with a planted (partly sequential) signal
# ------------------------------------------------------------------------- #
def _self_test_data(out_dir: Path) -> dict[str, Any]:
    """Fabricate features/targets/baseline with a KNOWN incremental+sequential
    signal, exercising every code path without data_io or the PVC. Also writes
    fake targets.npz/baseline_inputs.npz so the real loader path is exercised too.
    """
    print("[self-test] fabricating synthetic data with a planted signal")
    rng = np.random.default_rng(0)
    n_fam, per_fam = 40, 5
    N = n_fam * per_fam
    L, dvlm = 8, 4096
    d1, d2, K, S = 128, 96, 8, 64

    families = np.array([f"fam{f:03d}" for f in range(n_fam) for _ in range(per_fam)])
    splits = np.array(
        [
            ("In-Domain_50" if f < n_fam // 2 else "Out-of-Domain_50")
            for f in range(n_fam)
            for _ in range(per_fam)
        ]
    )
    clip_ids = np.array([f"{families[i]}/{i % per_fam}" for i in range(N)])

    # latent factors: family-level + instance-level (the "solution" specifics)
    fam_lat = {fam: rng.standard_normal(32) for fam in set(families)}
    inst_lat = rng.standard_normal((N, 32))
    fam_arr = np.stack([fam_lat[f] for f in families])

    # reasoning global: encodes BOTH family and instance latents + Qwen-like massive activations
    Wg = rng.standard_normal((64, L * dvlm)) * 0.02
    glob = (
        np.concatenate([fam_arr, inst_lat], axis=1) @ Wg + rng.standard_normal((N, L * dvlm)) * 0.1
    )
    glob[:, :5] += rng.standard_normal((N, 5)) * 50.0  # massive activations
    glob = glob.astype(np.float32)

    # first frame: family-only (the input the generator already has)
    Wff = rng.standard_normal((32, d1))
    first_dino = (fam_arr @ Wff + rng.standard_normal((N, d1)) * 0.3).astype(np.float32)
    first_sig = (
        fam_arr @ rng.standard_normal((32, d2)) + rng.standard_normal((N, d2)) * 0.3
    ).astype(np.float32)
    prompt_sig = (
        fam_arr @ rng.standard_normal((32, d2)) + rng.standard_normal((N, d2)) * 0.3
    ).astype(np.float32)

    # final frame target: family + INSTANCE (so reasoning is incrementally decodable)
    Wfin = rng.standard_normal((32, d1))
    Winst = rng.standard_normal((32, d1))
    final_dino = (
        fam_arr @ Wfin + inst_lat @ Winst * 1.5 + rng.standard_normal((N, d1)) * 0.2
    ).astype(np.float32)
    final_sig = (
        fam_arr @ rng.standard_normal((32, d2)) + inst_lat @ rng.standard_normal((32, d2)) * 1.5
    ).astype(np.float32)

    # trajectory: GENUINELY sequential — frame k depends on a DISTINCT chunk of the
    # instance latent, and that chunk is planted at the SAME feature positions of a
    # DISTINCT reasoning slot. Recovering frame k therefore REQUIRES knowing WHICH
    # slot is slot k (a pooled/bag/order-shuffled view cannot: the chunks land on
    # identical feature positions, so pooling blends them and a per-clip shuffle
    # breaks the slot->frame alignment). This makes ordered >> shuffled the correct,
    # order-dependent expectation the self-test gate asserts. (An earlier version
    # planted phase*inst_lat in every slot — globally recoverable, so NOT sequential.)
    seq = rng.standard_normal((N, S, dvlm)).astype(np.float32) * 0.1
    traj = np.zeros((N, K, d1), np.float32)
    chunk = inst_lat.shape[1] // K  # 32 // 8 = 4 instance dims per frame
    Wtraj = rng.standard_normal((chunk, d1))
    for k in range(K):
        ck = inst_lat[:, k * chunk : (k + 1) * chunk]  # [N, chunk], distinct per frame
        traj[:, k] = fam_arr @ Wfin + ck @ Wtraj + rng.standard_normal((N, d1)) * 0.2
        # plant chunk_k at the SAME feature positions [:chunk] of slot k
        seq[:, k, :chunk] += ck

    # write fake npz so the real loader is exercised
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "targets.npz",
        clip_ids=clip_ids,
        final_dinov2_cls=final_dino,
        final_siglip_img=final_sig,
        traj_dinov2_cls=traj,
    )
    np.savez(
        out_dir / "baseline_inputs.npz",
        clip_ids=clip_ids,
        first_dinov2_cls=first_dino,
        first_siglip_img=first_sig,
        prompt_siglip_txt=prompt_sig,
    )

    return {
        "clip_ids": clip_ids,
        "families": families,
        "splits": splits,
        "global": glob,
        "seq": seq.astype(np.float16),
        "targets": {
            "final_dinov2_cls": final_dino,
            "final_siglip_img": final_sig,
            "traj_dinov2_cls": traj,
        },
        "baseline": {
            "first_dinov2_cls": first_dino,
            "first_siglip_img": first_sig,
            "prompt_siglip_txt": prompt_sig,
        },
    }


if __name__ == "__main__":
    main()
