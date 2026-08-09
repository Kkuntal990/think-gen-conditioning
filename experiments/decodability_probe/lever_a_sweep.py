#!/usr/bin/env python
"""Lever A: geometry / pooling / layer sweep on the EXISTING reasoning caches.

THROWAWAY probe extension. Reuses run_all.py's CV machinery + cached targets, and
data_io.py's cache loading/token-masking helpers. NO re-extraction, NO training,
NO target re-encoding. The question is the SAME incremental one:

    Delta = cos(reasoning_variant + first + prompt)  -  cos(first + prompt)

but now we vary the *representation geometry* of the reasoning block to decisively
separate an EXTRACTION/POOLING ARTIFACT from TRUE CONTENT ABSENCE. The established
v2 result was NO_SIGNAL under {answer/think region, mean pooling, all-8-layers
concat, per-dim StandardScaler}. This sweep goes BEYOND that on four axes:

  GEOMETRY (fit TRAIN-fold ONLY — mirrors run_all's per-fold StandardScaler):
    * none          — StandardScaler only (== the established path; regression anchor)
    * whiten        — PCA whitening (full covariance), train-fit  [arXiv:2104.05274]
    * droppc<k>     — project out the top-k train principal components
    * dropmassive<k>— drop the k dims with largest train mean-|activation|
                      [massive activations arXiv:2402.17762]
  POOLING (beyond mean; hooks live in data_io.pool_tokens):
    * mean          — per-layer mean over kept tokens (the established path)
    * last          — the LAST kept token (last-generated; ≥ mean under a causal
                      mask, [NV-Embed arXiv:2405.17428])
    * summary_slot  — PromptEOL compression-slot proxy [arXiv:2307.16645] (== last
                      token on a frozen cache; a true slot needs Lever B re-extraction)
    * max           — per-dim max over kept tokens
    * mean_nolead   — mean EXCLUDING the first `--drop-lead` kept positions
                      (attention-sink / BOS exclusion, [arXiv:2309.17453]) — HONEST
                      only on reasoning_all (see REGION)
  LAYERS: each of the 8 tap layers individually + the all-layer concat.
  REGION: reasoning_think (THINK ∩ all), reasoning_answer (committed tail), and
    reasoning_all (ALL cached tokens — the ONLY region whose leading token is the
    absolute BOS/image sink, so the mean_nolead sink-exclusion test is honest there).

CRITICAL correctness (every guard is enforced in code, not just documented):
  * EVERY preprocessing step (pooling excepted — it is label-free and per-clip) is
    fit on the TRAIN fold ONLY. Geometry.fit(Xtr) then .transform(Xtr/Xte); the
    final estimator is run_all._ridge_probe / _mlp_probe (train-only StandardScaler).
  * Geometry touches ONLY the reasoning block; `first`+`prompt` are hstacked RAW so
    the baseline path stays bit-identical to run_all's `first+prompt` anchor.
  * Incremental-over-(first+prompt) framing kept — pure first-frame recovery cannot
    masquerade as success.
  * MULTIPLE COMPARISONS: ONE pre-registered PRIMARY cell (below); everything else
    is EXPLORATORY. A positive must clear BOTH CV schemes AND a LABEL-SHUFFLE
    permutation control: the observed Δcos must exceed the null's upper tail (p95
    over N_SHUFFLE=20 draws) on every cell, and the shuffled |Δ| must stay below
    COS_EPS/2 — otherwise it is noise (this also absorbs whitening's small-fold
    variance-inflation, since whitening runs inside the null too).
  * PROBE SELECTIVITY [arXiv:1909.03368]: the primary cell is also run with the MLP;
    a high-capacity probe that STILL can't fit is strong evidence of true absence.

PRE-REGISTERED PRIMARY (literature prediction — decided before looking at outputs):
    region=reasoning_think, pooling=last, geometry=whiten,
    layer=single mid-late tap (tap index 31 == tap-array position 6),
    target=dino_cls, probe=ridge, BOTH CV schemes, cleared iff on EVERY split×CV cell
    Δcos ≥ COS_EPS AND Δcos > label-shuffle null p95 AND shuffled max|Δ| < COS_EPS/2.

Run (on the pod, existing deps only):
    python lever_a_sweep.py --out-dir /outputs/analysis/decodability_probe
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

import data_io
import encode_targets  # noqa: F401  (kept for parity / DINOV2_ID in report)
import run_all

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
POOLED_FILE = "lever_a_pooled_v2.npz"     # per-clip pooled reasoning cache (v2: +reasoning_all, +summary_slot)
POOLED_SCHEMA = 2
POOLINGS = data_io.POOLINGS               # ("mean","last","max","mean_nolead","summary_slot") — hooks in data_io
# GEOMETRY fit TRAIN-fold ONLY. `none` is the StandardScaler-only anchor (== the
# established v2 path). The droppc<k>/dropmassive<k> families are a small k-sweep so
# a "signal lives in / survives removal of the top-k subspace" claim can be read off.
GEOMETRIES = ("none", "whiten", "droppc1", "droppc3", "droppc4", "dropmassive8", "dropmassive50")
# reasoning_all is REQUIRED for a HONEST attention-sink test: its leading token IS
# the absolute BOS/image sink, so mean_nolead there genuinely drops the sink
# (arXiv:2309.17453). On THINK/answer the leading token is not the sink, so
# mean_nolead only drops a deliberation stub (documented in data_io.pool_tokens).
REGIONS = ("reasoning_think", "reasoning_answer", "reasoning_all")
GRID_TARGETS = ("dino_cls", "siglip")
COS_EPS = run_all.COS_EPS                  # reuse the same "meaningful" threshold
SHUFFLE_EPS = COS_EPS / 2.0                # label-shuffle max Δ must be below this (context bar)
N_SHUFFLE = 20                             # permutation repeats (>=20 so the p95 null is usable)
WHITEN_MAX_FRAC = 0.5                      # cap whitening n_components to WHITEN_MAX_FRAC*N_train
SEED = run_all.SEED
DROP_LEAD_DEFAULT = 4                      # sink/BOS positions dropped by mean_nolead

# Pre-registered PRIMARY cell (index 6 in the 8-tap array = tap layer idx 31).
PRIMARY = {
    "region": "reasoning_think",
    "pooling": "last",
    "geometry": "whiten",
    "layer": 6,                # tap-array position; -1 == all-layer concat
    "target": "dino_cls",
    "probe": "ridge",
}


# --------------------------------------------------------------------------- #
# Pooling (label-free, per-clip -> no leakage; computed once, cached)
# --------------------------------------------------------------------------- #
def _pool_hidden(hidden: np.ndarray, pooling: str, drop_lead: int) -> np.ndarray:
    """hidden [L, Tk, d] -> pooled [L, d] via the shared, label-free data_io hook."""
    return data_io.pool_tokens(hidden, pooling, drop_lead)


def _pooled_for_clip(clip, drop_lead: int) -> dict:
    """Load ONE cache and return {region: [n_pool, L, d]} for all + think + answer regions.

    Reuses data_io's token-masking helpers so the region/stage/answer-tail semantics
    are IDENTICAL to the established probe. Raises (clip dropped) if a v2 tag is
    missing, mirroring load_reasoning_variants. ``reasoning_all`` keeps EVERY cached
    token (its leading token is the absolute BOS/image sink -> honest sink test).
    """
    rec = data_io._load_cache(clip.cache_path)
    hidden_full = data_io._to_f32_np(rec["hidden"])          # [L, T, d]
    L, T, d = hidden_full.shape
    token_region = data_io._int_np(rec["token_region"]) if rec.get("token_region") is not None else None
    stage_mask = data_io._int_np(rec["stage_mask"]) if rec.get("stage_mask") is not None else None
    if token_region is None or token_region.shape[0] != T:
        raise ValueError(f"{clip.clip_id}: token_region absent/mismatched (need v2)")
    if stage_mask is None or stage_mask.shape[0] != T:
        raise ValueError(f"{clip.clip_id}: stage_mask absent/mismatched (need v2)")
    na = rec.get("num_answer_tokens")
    num_answer = int(na) if na is not None else None
    del rec

    all_keep = data_io._token_mask(T, token_region, stage_mask, None, "all")
    think_keep = data_io._token_mask(T, token_region, stage_mask, (data_io.REGION_THINK,), "all")
    answer_base = data_io._token_mask(T, token_region, stage_mask, (data_io.REGION_THINK,), "postgen")
    answer_keep = data_io._tail_of_keep(answer_base, num_answer)

    out = {}
    region_keeps = {
        "reasoning_think": think_keep,
        "reasoning_answer": answer_keep,
        "reasoning_all": all_keep,
    }
    for name in REGIONS:
        h = hidden_full[:, region_keeps[name], :]            # [L, Tk, d]
        stack = np.stack([_pool_hidden(h, p, drop_lead) for p in POOLINGS], axis=0)  # [n_pool, L, d]
        out[name] = stack.astype(np.float32)
    return out


def build_pooled(clip_ids, id2clip, out_dir: Path, drop_lead: int, force: bool):
    """Stream caches ONCE -> per-clip pooled arrays for every (region, pooling, layer).

    Returns (pooled, keep). `pooled[region]` has shape [N_kept, n_pool, L, d].
    Cached to POOLED_FILE keyed by clip order + schema + drop_lead + poolings so a
    stale file can never be silently reused (mirrors run_all's features_v2 guard).
    """
    fpath = out_dir / POOLED_FILE
    if fpath.is_file() and not force:
        z = np.load(fpath, allow_pickle=True)
        ids_ok = "clip_ids" in z.files and [str(x) for x in z["clip_ids"]] == list(clip_ids)
        schema_ok = "schema" in z.files and int(z["schema"]) == POOLED_SCHEMA
        lead_ok = "drop_lead" in z.files and int(z["drop_lead"]) == drop_lead
        pool_ok = "poolings" in z.files and [str(x) for x in z["poolings"]] == list(POOLINGS)
        if ids_ok and schema_ok and lead_ok and pool_ok:
            print(f"[lever_a] reusing {fpath}", flush=True)
            keep = np.asarray(z["keep"], dtype=bool)
            return {r: z[r] for r in REGIONS}, keep
        print(f"[lever_a] {fpath.name} stale -> rebuilding", flush=True)

    acc = {r: [] for r in REGIONS}
    keep = np.ones(len(clip_ids), dtype=bool)
    t0 = time.time()
    for i, cid in enumerate(clip_ids):
        try:
            p = _pooled_for_clip(id2clip[cid], drop_lead)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"[lever_a] pooling failed {cid}: {exc}")
            keep[i] = False
            continue
        for r in REGIONS:
            acc[r].append(p[r])
        if (i + 1) % 50 == 0:
            print(f"[lever_a] pooled {i + 1}/{len(clip_ids)} ({time.time() - t0:.0f}s)", flush=True)
    if not acc[REGIONS[0]]:
        raise SystemExit("[lever_a] all caches failed to pool -- check --cache-root / v2 schema")
    pooled = {r: np.stack(acc[r]).astype(np.float32) for r in REGIONS}  # [Nk, n_pool, L, d]
    np.savez_compressed(
        fpath,
        clip_ids=np.array(list(clip_ids)),
        keep=np.asarray(keep, dtype=bool),
        schema=np.int64(POOLED_SCHEMA),
        drop_lead=np.int64(drop_lead),
        poolings=np.array(list(POOLINGS)),
        **{r: pooled[r] for r in REGIONS},
    )
    print(f"[lever_a] wrote {fpath}  think={pooled['reasoning_think'].shape}", flush=True)
    return pooled, keep


# --------------------------------------------------------------------------- #
# Per-fold geometry transforms (fit TRAIN-fold ONLY -> no leakage)
# --------------------------------------------------------------------------- #
class _Identity:
    def fit(self, X):  # noqa: D401
        return self

    def transform(self, X):
        return X


class _Whiten:
    """PCA whitening on TRAIN covariance.

    n_components is capped to ``min(WHITEN_MAX_FRAC*N_train, N_train-1, F)`` rather
    than the full train rank: at N<<F, whitening the smallest-variance directions
    (estimated from ~40 samples on a 50-clip split) amplifies noise and can
    manufacture an apparent Δ. Halving the retained rank cuts that false-positive
    risk before the label-shuffle guard even runs. ``nc`` is recorded for the report.
    """

    def __init__(self, seed=SEED):
        self.seed = seed
        self.nc = None

    def fit(self, X):
        from sklearn.decomposition import PCA

        nc = int(min(int(WHITEN_MAX_FRAC * X.shape[0]), X.shape[0] - 1, X.shape[1]))
        nc = max(1, nc)
        self.nc = nc
        self.pca = PCA(n_components=nc, whiten=True, svd_solver="randomized", random_state=self.seed).fit(X)
        return self

    def transform(self, X):
        return self.pca.transform(X)


class _DropTopPC:
    """Project OUT the top-k train principal components (residual space)."""

    def __init__(self, k, seed=SEED):
        self.k = k
        self.seed = seed

    def fit(self, X):
        from sklearn.decomposition import PCA

        nc = int(min(self.k, X.shape[0] - 1, X.shape[1]))
        nc = max(1, nc)
        self.mean = X.mean(axis=0, keepdims=True)
        self.comp = PCA(n_components=nc, svd_solver="randomized", random_state=self.seed).fit(X - self.mean).components_
        return self

    def transform(self, X):
        Xc = X - self.mean
        return Xc - (Xc @ self.comp.T) @ self.comp


class _DropMassive:
    """Drop the k dims with the largest TRAIN mean-|activation| (massive activations)."""

    def __init__(self, k):
        self.k = k

    def fit(self, X):
        mag = np.abs(X).mean(axis=0)
        k = int(min(self.k, X.shape[1] - 1))
        self.drop = set(np.argsort(-mag)[:k].tolist()) if k > 0 else set()
        self.keep = np.array([i for i in range(X.shape[1]) if i not in self.drop], dtype=int)
        return self

    def transform(self, X):
        return X[:, self.keep]


def _make_geom(name: str):
    if name == "none":
        return _Identity()
    if name == "whiten":
        return _Whiten()
    if name.startswith("droppc"):
        return _DropTopPC(int(name[len("droppc"):]))
    if name.startswith("dropmassive"):
        return _DropMassive(int(name[len("dropmassive"):]))
    raise ValueError(f"unknown geometry {name!r}")


# --------------------------------------------------------------------------- #
# CV: incremental Δcos for one (Rmat, geometry, probe) cell
# --------------------------------------------------------------------------- #
def _cv_delta(Rmat, first, prompt, Y, folds, geom_name, probe, device):
    """Per-fold: geometry(reasoning)+first+prompt vs first+prompt. Returns Δcos.

    Geometry fit on Rmat[tr] ONLY; first/prompt hstacked RAW so the baseline path is
    bit-identical to run_all's `first+prompt`. Final estimator = run_all probe
    (train-only StandardScaler), so massive-activation removal is never skipped.
    """
    base_blocks = [b for b in (first, prompt) if b is not None and b.shape[1] > 0]
    base_full = np.hstack(base_blocks) if base_blocks else np.zeros((len(Y), 0), np.float32)
    pred_full = np.zeros_like(Y, dtype=np.float64)
    pred_base = np.zeros_like(Y, dtype=np.float64)
    for tr, te in folds:
        g = _make_geom(geom_name).fit(Rmat[tr])
        Rtr, Rte = g.transform(Rmat[tr]), g.transform(Rmat[te])
        Xtr = np.hstack([Rtr, base_full[tr]]).astype(np.float32)
        Xte = np.hstack([Rte, base_full[te]]).astype(np.float32)
        if probe == "ridge":
            pred_full[te] = run_all._ridge_probe(Xtr, Y[tr], Xte)
            pred_base[te] = (run_all._ridge_probe(base_full[tr], Y[tr], base_full[te])
                             if base_full.shape[1] else np.repeat(Y[tr].mean(0, keepdims=True), len(te), 0))
        else:
            pred_full[te] = run_all._mlp_probe(Xtr, Y[tr], Xte, device)
            pred_base[te] = (run_all._mlp_probe(base_full[tr], Y[tr], base_full[te], device)
                             if base_full.shape[1] else np.repeat(Y[tr].mean(0, keepdims=True), len(te), 0))
    full_cos = float(run_all._cos_rows(pred_full, Y).mean())
    base_cos = float(run_all._cos_rows(pred_base, Y).mean())
    return full_cos - base_cos, full_cos, base_cos


def _cv_delta_shuffled(Rmat, first, prompt, Y, folds, geom_name, probe, device, n=N_SHUFFLE):
    """Label-shuffle permutation null: permute target ROWS and re-measure Δcos.

    A genuine positive must collapse to ~0 here AND the OBSERVED Δcos must exceed the
    null's upper tail (p95). Row-permutation breaks the X->Y map while preserving
    target marginals and re-runs the WHOLE per-fold pipeline (geometry re-fit
    included), so any whitening noise-amplification is inside the null too. Returns
    ``(mean|Δ|, max|Δ|, p95_signed)`` — the p95 is over the SIGNED null Δ (the
    one-sided upper bound the observed Δ must clear).
    """
    rng = np.random.default_rng(SEED)
    signed, absd = [], []
    for _ in range(n):
        perm = rng.permutation(len(Y))
        d, _, _ = _cv_delta(Rmat, first, prompt, Y[perm], folds, geom_name, probe, device)
        signed.append(d)
        absd.append(abs(d))
    return float(np.mean(absd)), float(np.max(absd)), float(np.percentile(signed, 95))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Lever A geometry/pooling/layer sweep (throwaway)")
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", default=data_io.DEFAULT_CACHE_ROOT)
    ap.add_argument("--out-dir", default=data_io.DEFAULT_OUT_DIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--drop-lead", type=int, default=DROP_LEAD_DEFAULT)
    ap.add_argument("--force-pooled", action="store_true")
    ap.add_argument("--grid", action="store_true", help="run the full exploratory grid (else primary+anchor only)")
    ap.add_argument(
        "--primary-region", default=None, choices=list(REGIONS),
        help="override the pre-registered PRIMARY cell's region (the cell that gets the "
             "label-shuffle null + MLP-selectivity check). For the v2 ENDSTATE/VLWM "
             "approaches this MUST be 'reasoning_answer' (answer span = the hypothesis); "
             "v1 defaults to 'reasoning_think'.",
    )
    args = ap.parse_args()

    # Reassign the PRIMARY cell's region BEFORE it is copied into any run/report (it is
    # read via dict(PRIMARY) and results['meta']['primary_spec']), so the override is
    # what the null + selectivity run and the headline verdict key on.
    if args.primary_region:
        PRIMARY["region"] = args.primary_region
        print(f"[lever_a] PRIMARY region overridden -> {PRIMARY['region']}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[lever_a] device={device} out_dir={out_dir}", flush=True)

    # ---- reuse discovery + cached targets (NO re-encode) -------------------- #
    clips = data_io.list_clips(args.gt_base, args.cache_root, require_cache=True)
    if args.limit:
        clips = clips[: args.limit]
    if not clips:
        raise SystemExit("[lever_a] no clips found")
    id2clip = {c.clip_id: c for c in clips}

    tgt_path, base_path = out_dir / "targets.npz", out_dir / "baseline_inputs.npz"
    if not (tgt_path.is_file() and base_path.is_file()):
        raise SystemExit("[lever_a] targets.npz / baseline_inputs.npz missing -- run run_all.py first "
                         "(this sweep REUSES cached targets, never re-encodes)")
    T = np.load(tgt_path, allow_pickle=True)
    B = np.load(base_path, allow_pickle=True)
    clip_ids = [str(x) for x in T["clip_ids"]]
    assert [str(x) for x in B["clip_ids"]] == clip_ids, "targets/baselines clip order mismatch"
    stale = [cid for cid in clip_ids if cid not in id2clip]
    if stale:
        raise SystemExit(f"[lever_a] targets.npz stale ({len(stale)} unknown ids e.g. {stale[:3]})")

    # ---- pooled reasoning (single load per clip) --------------------------- #
    pooled, keep = build_pooled(clip_ids, id2clip, out_dir, args.drop_lead, args.force_pooled)
    kmask = np.asarray(keep, dtype=bool)
    clip_ids = [c for c, k in zip(clip_ids, kmask) if k]

    def _sel(a):
        return np.asarray(a)[kmask]

    dino_cls = _sel(T["final_dino_cls"]).astype(np.float32)
    siglip = _sel(T["final_siglip"]).astype(np.float32)
    first = np.hstack([_sel(B["first_dino_cls"]), _sel(B["first_siglip"])]).astype(np.float32)
    prompt = _sel(B["prompt_siglip"]).astype(np.float32)
    targets = {"dino_cls": dino_cls, "siglip": siglip}

    # pooled arrays were saved as the kept subset already; re-align defensively.
    for r in REGIONS:
        if pooled[r].shape[0] != len(clip_ids):
            pooled[r] = pooled[r][kmask]

    splits = np.array([cid.split("/")[0] for cid in clip_ids])
    tasks = np.array(["/".join(cid.split("/")[:2]) for cid in clip_ids])
    idxs = np.array([cid.split("/")[-1] for cid in clip_ids])
    n_pool, L, d = pooled[REGIONS[0]].shape[1:]
    print(f"[lever_a] N={len(clip_ids)} n_pool={n_pool} L={L} d={d} "
          f"splits={dict(zip(*np.unique(splits, return_counts=True)))}", flush=True)

    def _Rmat(region, pooling, layer):
        """[N, F] reasoning matrix for one (region, pooling, layer) cell (rows of `srows` applied by caller)."""
        pi = POOLINGS.index(pooling)
        arr = pooled[region][:, pi]                       # [N, L, d]
        if layer < 0:                                     # all-layer concat
            return arr.reshape(arr.shape[0], -1).astype(np.float32)
        return arr[:, layer, :].astype(np.float32)

    # ---- cell runner over both splits x both CV --------------------------- #
    def _run_cell(cell, with_shuffle, with_mlp):
        region, pooling, layer = cell["region"], cell["pooling"], cell["layer"]
        target, probe = cell["target"], cell["probe"]
        rec = {"cell": cell, "by": {}}
        for ds in sorted(np.unique(splits).tolist()):
            srows = np.where(splits == ds)[0]
            s_fam, s_idx = tasks[srows], idxs[srows]
            Rmat = _Rmat(region, pooling, layer)[srows]
            Y = targets[target][srows]
            first_s, prompt_s = first[srows], prompt[srows]
            for cv in ("within_family", "cross_family"):
                folds = (run_all._within_family_folds(s_fam, s_idx) if cv == "within_family"
                         else run_all._group_kfold_folds(s_fam))
                d_cos, full_cos, base_cos = _cv_delta(Rmat, first_s, prompt_s, Y, folds, cell["geometry"], probe, device)
                entry = {"delta_cos": d_cos, "full_cos": full_cos, "base_cos": base_cos}
                if with_shuffle:
                    sh_mean, sh_max, sh_p95 = _cv_delta_shuffled(
                        Rmat, first_s, prompt_s, Y, folds, cell["geometry"], probe, device)
                    entry["shuffle_delta_mean"] = sh_mean
                    entry["shuffle_delta_max"] = sh_max
                    entry["shuffle_delta_p95"] = sh_p95
                    # decisive per-cell gate: observed Δ must beat the null's upper tail
                    entry["beats_null_p95"] = bool(d_cos > sh_p95)
                rec["by"][f"{ds}/{cv}"] = entry
        rec["min_delta_cos"] = min(v["delta_cos"] for v in rec["by"].values())
        rec["max_delta_cos"] = max(v["delta_cos"] for v in rec["by"].values())
        # explicit within- vs cross-family min Δcos (the LENS's "Δcos within/cross" view)
        wf = [v["delta_cos"] for k, v in rec["by"].items() if k.endswith("within_family")]
        cf = [v["delta_cos"] for k, v in rec["by"].items() if k.endswith("cross_family")]
        rec["within_min_delta_cos"] = min(wf) if wf else float("nan")
        rec["cross_min_delta_cos"] = min(cf) if cf else float("nan")
        return rec

    results = {"primary": None, "primary_mlp": None, "exploratory": [], "meta": {
        "n_clips": len(clip_ids), "drop_lead": args.drop_lead, "cos_eps": COS_EPS,
        "shuffle_eps": SHUFFLE_EPS, "n_shuffle": N_SHUFFLE, "whiten_max_frac": WHITEN_MAX_FRAC,
        "poolings": list(POOLINGS), "geometries": list(GEOMETRIES),
        "regions": list(REGIONS), "primary_spec": PRIMARY, "cache_root": args.cache_root,
    }}

    # ---- PRE-REGISTERED PRIMARY (ridge + shuffle, and the MLP selectivity run) #
    print("[lever_a] === PRE-REGISTERED PRIMARY ===", flush=True)
    results["primary"] = _run_cell(dict(PRIMARY), with_shuffle=True, with_mlp=False)
    prim_mlp = dict(PRIMARY)
    prim_mlp["probe"] = "mlp"
    results["primary_mlp"] = _run_cell(prim_mlp, with_shuffle=True, with_mlp=True)

    def _primary_verdict(rec):
        # (1) Δcos clears the "meaningful" bar on ALL split×CV cells, AND
        # (2) observed Δ beats the permutation null's upper tail (p95) on all cells, AND
        # (3) the max shuffled |Δ| stays below the context bar (SHUFFLE_EPS).
        cv_ok = all(v["delta_cos"] >= COS_EPS for v in rec["by"].values())
        p95_ok = all(v.get("beats_null_p95", False) for v in rec["by"].values())
        shuf_ok = all(v.get("shuffle_delta_max", 1.0) < SHUFFLE_EPS for v in rec["by"].values())
        return bool(cv_ok and p95_ok and shuf_ok)

    p_ridge = _primary_verdict(results["primary"])
    p_mlp = _primary_verdict(results["primary_mlp"])
    for tag, rec in (("ridge", results["primary"]), ("mlp", results["primary_mlp"])):
        print(f"[lever_a] PRIMARY({tag}): "
              + " ".join(f"{k} Δ={v['delta_cos']:+.4f}(p95={v.get('shuffle_delta_p95', float('nan')):+.4f},"
                         f"shuf≤{v.get('shuffle_delta_max', float('nan')):.4f})"
                         for k, v in rec["by"].items()), flush=True)

    # ---- EXPLORATORY GRID (ridge only; shuffle only for cells that clear CV) - #
    if args.grid:
        layers = list(range(L)) + [-1]
        cells = [
            {"region": r, "pooling": p, "geometry": g, "layer": ly, "target": t, "probe": "ridge"}
            for r in REGIONS for p in POOLINGS for g in GEOMETRIES for ly in layers for t in GRID_TARGETS
        ]
        print(f"[lever_a] exploratory grid: {len(cells)} cells", flush=True)
        for ci, cell in enumerate(cells):
            rec = _run_cell(cell, with_shuffle=False, with_mlp=False)
            # only spend permutations where BOTH CV schemes clear -> candidate positive
            if rec["min_delta_cos"] >= COS_EPS:
                sh = _run_cell(cell, with_shuffle=True, with_mlp=False)
                rec["by"] = sh["by"]
                rec["shuffle_ran"] = True
            results["exploratory"].append(rec)
            if (ci + 1) % 50 == 0:
                print(f"[lever_a] grid {ci + 1}/{len(cells)}", flush=True)
        # rank exploratory candidates by min Δcos across the 4 (split×CV) cells.
        # A survivor must clear BOTH CV schemes (min_delta_cos>=COS_EPS, already the
        # shuffle gate), keep the shuffled |Δ| below the context bar, AND beat the
        # permutation null p95 on every cell.
        cand = [r for r in results["exploratory"] if r.get("shuffle_ran")
                and all(v.get("shuffle_delta_max", 1.0) < SHUFFLE_EPS for v in r["by"].values())
                and all(v.get("beats_null_p95", False) for v in r["by"].values())]
        cand.sort(key=lambda r: r["min_delta_cos"], reverse=True)
        results["exploratory_survivors"] = cand[:20]

    # ---- write + summary --------------------------------------------------- #
    (out_dir / "lever_a_results.json").write_text(json.dumps(results, indent=2, default=float))
    _write_report(out_dir, results, p_ridge, p_mlp)
    print("\n================ LEVER A SUMMARY ================", flush=True)
    print(f"PRIMARY spec: {PRIMARY}", flush=True)
    print(f"PRIMARY ridge cleared (both CV + shuffle): {p_ridge}", flush=True)
    print(f"PRIMARY mlp   cleared (selectivity):       {p_mlp}", flush=True)
    if args.grid:
        surv = results.get("exploratory_survivors", [])
        print(f"exploratory survivors (both CV clear + shuffle≈0): {len(surv)}", flush=True)
        for r in surv[:10]:
            c = r["cell"]
            print(f"  {c['region']}/{c['pooling']}/{c['geometry']}/L{c['layer']}/{c['target']} "
                  f"minΔ={r['min_delta_cos']:+.4f}", flush=True)
    else:
        print("(exploratory grid skipped; pass --grid to run it)", flush=True)
    print(f"wrote: {out_dir}/lever_a_results.json , {out_dir}/lever_a_report.md", flush=True)
    print("================================================", flush=True)


def _write_report(out_dir: Path, results: dict, p_ridge: bool, p_mlp: bool) -> None:
    m = results["meta"]
    L = []
    L.append("# Lever A — geometry / pooling / layer sweep (throwaway)\n")
    L.append("_Incremental-over-(first+prompt) decodability of the frozen reasoning cache under "
             "varied representation geometry. Reuses run_all CV + cached targets; NO re-extraction. "
             "All preprocessing fit TRAIN-fold only; positives require BOTH CV schemes AND a "
             "label-shuffle control._\n")
    L.append(f"- clips: **{m['n_clips']}**  | poolings: {m['poolings']}  | geometries: {m['geometries']}  "
             f"| regions: {m['regions']}  | drop_lead: {m['drop_lead']}")
    L.append(f"- thresholds: Δcos ≥ {m['cos_eps']} (both CV), label-shuffle max Δ < {m['shuffle_eps']}\n")
    L.append("## PRE-REGISTERED PRIMARY (bold)\n")
    L.append(f"**spec:** `{m['primary_spec']}`\n")
    L.append(f"- **ridge cleared:** {'**YES**' if p_ridge else 'no'}  "
             f"| **mlp cleared (selectivity):** {'**YES**' if p_mlp else 'no'}\n")
    L.append("| probe | split/CV | Δcos | full cos | base cos | null p95 | beats p95 | shuffle max |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tag, key in (("ridge", "primary"), ("mlp", "primary_mlp")):
        rec = results.get(key) or {"by": {}}
        for k, v in rec["by"].items():
            L.append(f"| {tag} | {k} | {v['delta_cos']:+.4f} | {v['full_cos']:.3f} | {v['base_cos']:.3f} | "
                     f"{v.get('shuffle_delta_p95', float('nan')):+.4f} | "
                     f"{'yes' if v.get('beats_null_p95') else 'no'} | "
                     f"{v.get('shuffle_delta_max', float('nan')):.4f} |")
    L.append("")
    if results.get("exploratory"):
        L.append("## Exploratory survivors (both CV clear AND shuffle≈0) — EXPLORATORY ONLY\n")
        L.append("_Multiple comparisons across region×pooling×geometry×layer×target: treat any survivor "
                 "as a hypothesis to confirm, NOT a result. A probe (esp. whitening at N≪F) that fits "
                 "shuffled labels above threshold is discarded here by construction._\n")
        surv = results.get("exploratory_survivors", [])
        if surv:
            L.append("| region | pooling | geometry | layer | target | Δcos within (min) | "
                     "Δcos cross (min) | min Δcos | max Δcos |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for r in surv:
                c = r["cell"]
                L.append(f"| {c['region']} | {c['pooling']} | {c['geometry']} | {c['layer']} | {c['target']} | "
                         f"{r.get('within_min_delta_cos', float('nan')):+.4f} | "
                         f"{r.get('cross_min_delta_cos', float('nan')):+.4f} | "
                         f"{r['min_delta_cos']:+.4f} | {r['max_delta_cos']:+.4f} |")
        else:
            L.append("_No exploratory cell cleared both CV schemes with a null shuffle control._")
        L.append("")
    L.append("## Method / confound guards\n")
    L.append("- Geometry (whiten / drop-PC / drop-massive) fit on the TRAIN fold ONLY; applied to the "
             "reasoning block ONLY (first+prompt hstacked raw), so the baseline anchor is unchanged.")
    L.append("- Final estimator = run_all `_ridge_probe`/`_mlp_probe` (train-only StandardScaler): "
             "massive-activation removal is never skipped even under geometry=none.")
    L.append(f"- **Whitening at N≪F amplifies low-variance (noise) directions** — n_components is "
             f"capped to {m.get('whiten_max_frac', WHITEN_MAX_FRAC)}·N_train (not full rank), and the "
             f"permutation null ({m.get('n_shuffle', N_SHUFFLE)} draws) is the guard: the OBSERVED Δ must "
             "exceed the null p95 (per cell) AND the shuffled |Δ| must stay below the context bar.")
    L.append("- **Drop-massive / drop-PC can delete real signal** — that is why `none` is retained as a "
             "regression anchor in every cell; a drop-only positive is only trusted if `none` is null.")
    L.append("- **Attention-sink test** [arXiv:2309.17453] is HONEST only on `reasoning_all` (its leading "
             "token IS the absolute BOS/image sink); on THINK/answer `mean_nolead` merely drops a "
             "deliberation stub, not the sink.")
    L.append("- **Probe selectivity** [arXiv:1909.03368]: the primary is also run with the MLP; MLP "
             "unable to fit == strong evidence of TRUE ABSENCE, not a linear-probe limitation.")
    L.append(f"- **Small-N / low statistical power:** only ~{m['n_clips']} clips TOTAL, split PER "
             "dataset-split (~50 clips, ~16 families, ~3 idx/family each) for every CV cell. This is a "
             "decisive SCREEN, not high-powered proof; a null is Type-II-limited. The headline is the "
             "PRE-REGISTERED primary cell only — the exploratory grid carries a multiple-comparisons "
             "penalty and is a hypothesis list, not a result.")
    (out_dir / "lever_a_report.md").write_text("\n".join(L))
    print(f"[lever_a] wrote {out_dir}/lever_a_report.md", flush=True)


if __name__ == "__main__":
    main()
