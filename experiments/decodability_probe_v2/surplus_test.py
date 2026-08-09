#!/usr/bin/env python
"""SURPLUS TEST — do the frozen VLM's HIDDEN STATES add anything over its own TEXT? (THROWAWAY).

THROWAWAY research code. Single-file implementation of the pre-registered
"surplus test" specification (v1): the decisive head-to-head between

  * arm A (BASELINE, allowed to use text) — embeddings of the VLM's OWN generated
    answer/think text (SigLIP capped + chunked, in-fold TF-IDF+SVD, a Qwen3-VL-8B
    text-only SELF-encode through the same taps + the same random projection, and a
    deliberately stronger differently-prompted endstate arm), and
  * arm B (THE EXPERIMENT) — a TRUE PER-TOKEN readout of the frozen hidden states:
    learned-query cross-attention over the RAW token sequence with a padding mask.
    NO mean-pooling. NO binning. Both are the confound every prior probe carried.

Why this is the one remaining test: `run_all.py`'s primary features mean-pooled all
kept tokens to ONE vector per layer (~1024:1), `lever_a_sweep.py` swept only
mean/last/max/summary variants of that same single vector, and
`attentive_readout_probe.py` attended over 64 *means*. Nothing has ever read
per-token structure. This module bypasses `data_io.load_reasoning` entirely (both
its "global" mean-pool and its "sequential" binning) and slices raw tokens itself
via `data_io._load_cache` + `data_io._token_mask` (+ `_tail_of_keep`).

Statistical spine (all pre-registered in ``PREREG.json``, hashed before any fitting):
  * PRIMARY statistic is NESTED/residual, hence monotone and falsifiable:
        surplus = cos(base+A_STACK | B_all/L2) - cos(base+A_STACK)
    An adequately-fit learner cannot score below the smaller feature set, so a
    negative surplus is a self-flagging OPTIMIZATION_FAILURE, not a null.
  * base = [first_dino_cls, first_siglip, prompt_siglip] — what WAN already has.
  * POOLING LADDER (same head, byte-identical parameter count, fixed sinusoidal PE):
        L0 (S=1, mean)  L1 (S=64 bins)  L2 (S=T, per-token)  L2p (L2 + mean at slot 0)
    `pooling_gain = cos(L2) - cos(L0)` decides, independently of A, whether the
    1024:1 averaging was ever the bottleneck.
  * Family-level inference (5 dependent siblings per family): 10k-draw cluster
    bootstrap + 10k family-block sign-flip permutations + realized ICC/ESS/MDE.
  * A null is INADMISSIBLE unless the synthetic per-token positive controls, the
    dominance/nesting gate, the fit-adequacy grid and the learning curve all pass.

Engineering: 500 clips x ~1570 tokens x 4096 dim x 8 layers is ~67 GB raw, so Phase 0
streams each cache once through a SEEDED, LABEL-FREE random projection (4096 -> 256
per tap; label-free ⇒ cannot leak) into an on-PVC fp16 memmap, in parallel
single-threaded fork workers. Column slices of that memmap give the tap views for free.

Run on the H100 lane via ``k8s/job-surplus-test.yaml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# run_all + data_io + encode_targets live in the sibling decodability_probe dir
# (same import idiom as attentive_readout_probe.py).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROBE = os.path.join(os.path.dirname(_HERE), "decodability_probe")
if _PROBE not in sys.path:
    sys.path.insert(0, _PROBE)
import data_io  # noqa: E402
import encode_targets  # noqa: E402
import run_all  # noqa: E402

# --------------------------------------------------------------------------- #
# Pre-registered constants
# --------------------------------------------------------------------------- #
COS_EPS = 0.02  # the project constant (run_all.COS_EPS) — do not invent a new bar
TAP_LAYERS_EXPECTED = (0, 5, 10, 15, 21, 26, 31, 36)
SCHEMA_VERSION_EXPECTED = 2
D_VLM = 4096
RP_DIM = 256
RP_SEED = 17
T_MAX = 2053  # measured max token count over the 500 planning caches -> no subsampling
PRIMARY_TAPS = (3, 5, 7)  # layers 15 / 26 / 36 (36 = what the LM head decodes from)
MID_TAPS = (3, 4, 5)  # layers 15 / 21 / 26 (secondary, free column slice)
ALL_TAPS = (0, 1, 2, 3, 4, 5, 6, 7)
L1_SLOTS = 64
N_QUERIES = 8
D_MODEL = 256
N_HEADS = 4
SEEDS = (0, 1, 2)
MAX_EPOCHS = 300
PATIENCE = 30
BATCH_ROWS = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
VAL_FRAC = 0.15
N_NULL_WITHIN = 24
N_NULL_GLOBAL = 12
MIN_NULL_DRAWS = 12  # below this a p95 is meaningless -> conjunct (c) is UNAVAILABLE, not passed
BOOT_DRAWS = 10000
SIGNFLIP_DRAWS = 10000
N_PARAMS_REF = 2036993  # head params at F=768, d_target=1024 (asserted for parity)
NORP_TAIL = 256  # no-RP control: last 256 tokens of layer 36, full 4096-d
A_CHUNK_WORDS = 48
A_CHUNK_OVERLAP = 8
A_CHUNK_MAX = 128
A5_TAIL = 768
TFIDF_SVD_DIM = 256
QWEN_MODEL_ID = "Qwen/Qwen3-VL-8B-Thinking"
BGE_ID = "BAAI/bge-large-en-v1.5"
PRIMARY_TARGET = "delta_dino"
PRIMARY_VIEW = "B_all"
PRIMARY_RUNG = "L2"
PRIMARY_CV = "within_family"
PRIMARY_ROWSET = "all500"
VIEWS = ("B_all", "B_img", "B_gen")
RUNGS = ("L0", "L1", "L2", "L2p")

# Optional tail, skipped in THIS order when the time budget is exceeded.
# NOTE: blocks that feed a VERDICT CONJUNCT are deliberately NOT in this list and are
# never routed through ``budget_left`` — the label-shuffle nulls (conjunct c), the
# cross-family confirmation (conjunct d) and the arm-A head cells (conjunct b', via
# A_ORACLE) must be funded before any diagnostic.
OPTIONAL_ORDER = (
    "view_all8",
    "ceiling",
    "secondary_targets",
    "b_to_atext",
    "norp",
    "order_shuffle",
    "per_split",
    "len_proxy",
    "learning_curve",
)


@contextmanager
def never_fatal(label: str):
    """Run an OPTIONAL/diagnostic block so it can never kill the run before the artifact.

    Catches ``BaseException`` (not just ``Exception``) because ``build_token_memory`` /
    ``build_memview`` / the fold asserts all signal with ``SystemExit`` — which would
    otherwise terminate the process AFTER ~90 min of H100 compute but BEFORE
    ``surplus_test_results.json`` and ``REPORT.md`` are written. ``KeyboardInterrupt`` is
    re-raised so the job stays killable.

    Args:
        label: Block name for the warning.

    Yields:
        None.
    """
    try:
        yield
    except KeyboardInterrupt:
        raise
    except BaseException as exc:  # noqa: BLE001 - optional block, must never block
        warnings.warn(f"[surplus] optional block {label} skipped: {type(exc).__name__}: {exc}")


def _torch():
    """Import torch with threads pinned + TF32 on (TF32 off costs ~5x on these shapes).

    Returns:
        The imported ``torch`` module.
    """
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch


# --------------------------------------------------------------------------- #
# Phase 0 — seeded label-free random projection + per-token memmap
# --------------------------------------------------------------------------- #
_R_GLOBAL: list[np.ndarray] = []  # inherited by fork workers; set before the pool


def rp_matrices(seed: int, n_taps: int, d_in: int, rp_dim: int) -> list[np.ndarray]:
    """Build the per-tap Johnson-Lindenstrauss sketch matrices.

    Label-free, so it may be precomputed OUTSIDE cross-validation and cannot leak.
    RP also commutes with mean-centering (Rᵀ(x−μ) = Rᵀx − Rᵀμ), so the load-bearing
    massive-activation ``feature_mean`` removal survives on the sketch.

    Args:
        seed: Base seed; tap ``l`` uses ``1000*seed + l``.
        n_taps: Number of tap layers.
        d_in: Input hidden width (4096).
        rp_dim: Output width per tap (256).

    Returns:
        List of ``n_taps`` float32 arrays of shape ``[d_in, rp_dim]``.
    """
    out = []
    for lay in range(n_taps):
        rng = np.random.default_rng(1000 * seed + lay)
        out.append(rng.standard_normal((d_in, rp_dim), dtype=np.float32) / np.sqrt(rp_dim))
    return out


def config_hash(cache_root: str, taps: tuple, rp_dim: int, rp_seed: int, t_max: int) -> str:
    """Hash the build config so a stale memmap can never be silently reused.

    Args:
        cache_root: Cache tree the memory was built from.
        taps: Expected tap-layer list.
        rp_dim: Random-projection width per tap.
        rp_seed: Random-projection seed.
        t_max: Token cap.

    Returns:
        12-hex-char sha256 prefix.
    """
    blob = json.dumps(
        {
            "cache_root": str(cache_root),
            "taps": list(taps),
            "rp_dim": int(rp_dim),
            "rp_seed": int(rp_seed),
            "t_max": int(t_max),
            "schema_version": SCHEMA_VERSION_EXPECTED,
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _build_one_clip(job: tuple) -> dict:
    """Worker: read one cache, project every tap, return the fp16 token block.

    Never retains a raw tensor. Runs single-threaded (thread env pinned by the Job).

    Args:
        job: ``(row, cache_path, t_max, norp_tap, norp_tail)``.

    Returns:
        Dict with the projected block, region/stage tags, texts and meta, or
        ``{"row": r, "err": str}`` on failure.
    """
    row, cache_path, t_max, norp_tap, norp_tail = job
    try:
        rec = data_io._load_cache(cache_path)
        reg = data_io._int_np(rec["token_region"])
        stg = data_io._int_np(rec["stage_mask"])
        na = int(rec["num_answer_tokens"])
        hidden = rec["hidden"]
        n_taps, n_tok, d_in = (int(x) for x in hidden.shape)
        taps = [int(x) for x in rec.get("tap_layers", [])]
        if tuple(taps) != tuple(TAP_LAYERS_EXPECTED):
            return {"row": row, "err": f"tap_layers={taps}"}
        cfg = rec.get("config", {}) or {}
        sv = int(cfg.get("schema_version", -1)) if isinstance(cfg, dict) else -1
        if sv < 0:  # some caches carry it at the top level instead of under config
            sv = int(rec.get("schema_version", -1) or -1)
        if sv != SCHEMA_VERSION_EXPECTED:
            return {"row": row, "err": f"schema_version={sv}"}
        if len(reg) != n_tok or len(stg) != n_tok:
            return {"row": row, "err": "region/stage length mismatch"}

        sel = None
        if n_tok > t_max:  # never expected to fire (measured max == T_MAX)
            sel = np.linspace(0, n_tok - 1, t_max).round().astype(int)

        blocks, maxabs = [], []
        for lay in range(n_taps):
            x = hidden[lay].float().numpy()  # [T, 4096]
            if sel is not None:
                x = x[sel]
            blocks.append(x @ _R_GLOBAL[lay])
            maxabs.append(float(np.abs(blocks[-1]).max()))
        arr = np.hstack(blocks).astype(np.float16)  # [T', n_taps*rp_dim]

        # No-RP control tail: kept in FLOAT32 on purpose. It is the RAW bf16 hidden
        # state, and Qwen's documented "massive activations" exceed fp16's 65504 —
        # a silent inf here would NaN the whole control cell.
        tail = hidden[norp_tap].float().numpy()
        if sel is not None:
            tail = tail[sel]
        tail = np.ascontiguousarray(tail[-norp_tail:], dtype=np.float32)
        norp_maxabs = float(np.abs(tail).max()) if tail.size else 0.0
        if tail.shape[0] < norp_tail:  # pad-front (never expected: min T = 1042)
            tail = np.vstack([np.zeros((norp_tail - tail.shape[0], d_in), np.float32), tail])

        if sel is not None:
            reg, stg = reg[sel], stg[sel]
        out = {
            "row": row,
            "arr": arr,
            "reg": reg.astype(np.int8),
            "stg": stg.astype(np.int8),
            "num_answer_tokens": na,
            "n_tokens": int(arr.shape[0]),
            "n_image_tokens": int(rec.get("num_image_tokens", int((reg == 1).sum()))),
            "answer_text": str(rec.get("answer_text", "") or ""),
            "think_text": str(rec.get("think_text", "") or ""),
            "prompt": str(rec.get("prompt", "") or ""),
            "norp": tail,
            "maxabs": maxabs,
            "norp_maxabs": norp_maxabs,
            "subsampled": sel is not None,
            "err": "",
        }
        del rec, hidden
        return out
    except Exception as exc:  # noqa: BLE001 - throwaway probe, per-clip best effort
        return {"row": row, "err": f"{type(exc).__name__}: {exc}"}


@dataclass
class TokenMemory:
    """The Phase-0 artifact: an fp16 per-token memmap plus its label-free index."""

    path: Path
    base: np.ndarray  # memmap [N, T_MAX, n_taps*rp_dim] fp16
    masks: dict[str, np.ndarray]  # view -> bool [N, T_MAX]
    n_tokens: np.ndarray  # [N] int32
    region_counts: np.ndarray  # [N, 4] int32
    num_answer: np.ndarray  # [N] int32
    norp: np.ndarray  # [N, NORP_TAIL, D_VLM] float32 (layer 36, no RP; fp16 would overflow)
    texts: dict[str, list[str]]
    meta: dict
    contiguous_prefix: bool


def build_token_memory(
    clips: list,
    out_dir: Path,
    cache_root: str,
    label: str,
    workers: int,
    t_max: int,
    force: bool,
) -> TokenMemory:
    """Stream every cache once -> RP'd per-token fp16 memmap + view index masks.

    Args:
        clips: ``data_io.Clip`` list (already aligned to the target rows).
        out_dir: Output dir on the PVC.
        cache_root: Cache tree being read (part of the config hash).
        label: Short tag for the artifact filenames ("planning", "diffceil").
        workers: Parallel fork readers (each single-threaded).
        t_max: Token cap.
        force: Rebuild even if a matching artifact exists.

    Returns:
        A populated :class:`TokenMemory`.
    """
    global _R_GLOBAL
    n = len(clips)
    n_taps = len(TAP_LAYERS_EXPECTED)
    f_all = n_taps * RP_DIM
    chash = config_hash(cache_root, TAP_LAYERS_EXPECTED, RP_DIM, RP_SEED, t_max)
    want_ids = [c.clip_id for c in clips]
    ids_sha = hashlib.sha256("\n".join(want_ids).encode()).hexdigest()
    mem_path = out_dir / f"mem_{label}_t{n_taps}_rp{RP_DIM}_{chash}.npy"
    idx_path = out_dir / f"mem_{label}_index_{chash}.npz"
    norp_path = out_dir / f"mem_{label}_l36_full{D_VLM}_cap{NORP_TAIL}_f32_{chash}.npy"
    meta_path = out_dir / f"build_meta_{label}_{chash}.json"

    _R_GLOBAL = rp_matrices(RP_SEED, n_taps, D_VLM, RP_DIM)

    if not force and mem_path.is_file() and idx_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        z = np.load(idx_path, allow_pickle=True)
        # The config hash covers (cache_root, taps, rp_dim, rp_seed, t_max, schema) but NOT
        # the clip SET. `align_rows` reorders targets.npz to the discovered clip order, so a
        # row-shuffled reuse would silently misalign arm B against the targets and produce a
        # clean-looking null. Mirror run_all._build_reasoning_features' `ids_ok` check.
        have_ids = [str(x) for x in z["clip_ids"]] if "clip_ids" in z.files else []
        ids_ok = have_ids == want_ids
        if int(meta.get("n_clips", -1)) == n and meta.get("config_hash") == chash and ids_ok:
            print(f"[surplus] reusing {mem_path.name} (hash {chash})", flush=True)
            base = np.load(mem_path, mmap_mode="r")
            norp = np.load(norp_path, mmap_mode="r") if norp_path.is_file() else None
            if norp is not None and norp.shape[0] != n:
                norp = None
            masks = {v: np.asarray(z[f"mask_{v}"], dtype=bool) for v in VIEWS}
            return TokenMemory(
                path=mem_path,
                base=base,
                masks=masks,
                n_tokens=np.asarray(z["n_tokens"], dtype=np.int32),
                region_counts=np.asarray(z["region_counts"], dtype=np.int32),
                num_answer=np.asarray(z["num_answer"], dtype=np.int32),
                norp=norp,
                texts={k: [str(x) for x in z[k]] for k in ("answer_text", "think_text")},
                meta=meta,
                contiguous_prefix=bool(meta.get("contiguous_prefix", True)),
            )
        why = "clip_ids mismatch" if not ids_ok else "config/n_clips mismatch"
        print(f"[surplus] {mem_path.name} stale ({why}) -> rebuilding", flush=True)

    base = np.lib.format.open_memmap(mem_path, mode="w+", dtype=np.float16, shape=(n, t_max, f_all))
    norp = np.lib.format.open_memmap(
        norp_path, mode="w+", dtype=np.float32, shape=(n, NORP_TAIL, D_VLM)
    )
    masks = {v: np.zeros((n, t_max), dtype=bool) for v in VIEWS}
    n_tokens = np.zeros(n, dtype=np.int32)
    region_counts = np.zeros((n, 4), dtype=np.int32)
    num_answer = np.zeros(n, dtype=np.int32)
    answer_text = [""] * n
    think_text = [""] * n
    prompts = [""] * n
    maxabs = np.zeros(n_taps, dtype=np.float64)
    norp_maxabs = 0.0
    n_sub = 0
    failures: list[str] = []
    contiguous = True

    jobs = [(i, str(c.cache_path), t_max, n_taps - 1, NORP_TAIL) for i, c in enumerate(clips)]
    t0 = time.time()
    done = 0
    mb = 0.0

    def _consume(res: dict) -> None:
        nonlocal done, mb, n_sub, contiguous, norp_maxabs
        done += 1
        row = res["row"]
        if res.get("err"):
            failures.append(f"{clips[row].clip_id}: {res['err']}")
            return
        arr = res["arr"]
        tt = int(arr.shape[0])
        base[row, :tt] = arr
        norp[row] = res["norp"]
        n_tokens[row] = tt
        num_answer[row] = int(res["num_answer_tokens"])
        reg, stg = res["reg"].astype(np.int64), res["stg"].astype(np.int64)
        for r in range(4):
            region_counts[row, r] = int((reg == r).sum())
        m_all = data_io._token_mask(tt, reg, stg, None, "all")
        m_img = data_io._token_mask(tt, reg, stg, (data_io.REGION_IMAGE,), "prefill")
        m_gen = data_io._tail_of_keep(
            data_io._token_mask(tt, reg, stg, (data_io.REGION_THINK,), "postgen"),
            int(res["num_answer_tokens"]),
        )
        masks["B_all"][row, :tt] = m_all
        masks["B_img"][row, :tt] = m_img
        masks["B_gen"][row, :tt] = m_gen
        if not (m_all.all()):
            contiguous = False
        answer_text[row] = res["answer_text"]
        think_text[row] = res["think_text"]
        prompts[row] = res["prompt"]
        np.maximum(maxabs, np.asarray(res["maxabs"], dtype=np.float64), out=maxabs)
        norp_maxabs = max(norp_maxabs, float(res.get("norp_maxabs", 0.0)))
        n_sub += int(bool(res["subsampled"]))
        mb += arr.nbytes / 1e6 + res["norp"].nbytes / 1e6
        if done % 25 == 0 or done == n:
            el = max(time.time() - t0, 1e-6)
            print(
                f"[surplus] build {label} {done}/{n} ({el:.0f}s, {mb / el:.0f} MB/s out)",
                flush=True,
            )

    if workers <= 1:
        for job in jobs:
            _consume(_build_one_clip(job))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for res in ex.map(_build_one_clip, jobs, chunksize=1):
                _consume(res)

    if failures:
        raise SystemExit(
            f"[surplus] {len(failures)}/{n} caches failed in Phase 0 (rows must stay "
            f"aligned to targets.npz); first: {failures[:3]}"
        )
    if float(maxabs.max()) >= 2e4:
        raise SystemExit(
            f"[surplus] projected max|.|={maxabs.max():.1f} risks fp16 overflow "
            "(65504); rerun with a larger rp_dim or a logged rescale"
        )
    base.flush()
    norp.flush()
    np.savez_compressed(
        idx_path,
        clip_ids=np.array(want_ids),
        n_tokens=n_tokens,
        region_counts=region_counts,
        num_answer=num_answer,
        answer_text=np.array(answer_text, dtype=object),
        think_text=np.array(think_text, dtype=object),
        prompt=np.array(prompts, dtype=object),
        **{f"mask_{v}": masks[v] for v in VIEWS},
    )
    meta = {
        "label": label,
        "config_hash": chash,
        "cache_root": str(cache_root),
        "tap_layers": list(TAP_LAYERS_EXPECTED),
        "rp_dim": RP_DIM,
        "rp_seed": RP_SEED,
        "t_max": int(t_max),
        "n_clips": int(n),
        "clip_ids_sha256": ids_sha,
        "f_all": int(f_all),
        "per_layer_maxabs": [float(x) for x in maxabs],
        "norp_maxabs": float(norp_maxabs),
        "norp_dtype": "float32",
        "n_subsampled_clips": int(n_sub),
        "contiguous_prefix": bool(contiguous),
        "build_sec": round(time.time() - t0, 1),
        "view_len_stats": {
            v: {
                "min": int(masks[v].sum(1).min()),
                "p50": int(np.percentile(masks[v].sum(1), 50)),
                "max": int(masks[v].sum(1).max()),
            }
            for v in VIEWS
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"[surplus] built {mem_path.name} {base.shape} in {meta['build_sec']:.0f}s; "
        f"view lens {meta['view_len_stats']}",
        flush=True,
    )
    return TokenMemory(
        path=mem_path,
        base=np.load(mem_path, mmap_mode="r"),
        masks=masks,
        n_tokens=n_tokens,
        region_counts=region_counts,
        num_answer=num_answer,
        norp=np.load(norp_path, mmap_mode="r"),
        texts={"answer_text": answer_text, "think_text": think_text},
        meta=meta,
        contiguous_prefix=contiguous,
    )


# --------------------------------------------------------------------------- #
# The pooling ladder — same head, same params, only S changes
# --------------------------------------------------------------------------- #
@dataclass
class MemView:
    """A per-clip token memory at one rung of the pooling ladder.

    ``arr`` is ``[N, S, F]`` fp16 (global row indexing; pad slots are zero) and
    ``lengths`` gives each clip's valid slot count for the key-padding mask.
    """

    name: str
    rung: str
    arr: np.ndarray
    lengths: np.ndarray
    f_dim: int

    @property
    def s_max(self) -> int:
        return int(self.arr.shape[1])


def tap_columns(taps: tuple[int, ...], rp_dim: int = RP_DIM) -> np.ndarray:
    """Column indices selecting a set of tap layers out of the concatenated sketch.

    Args:
        taps: Tap indices into the 8-tap array.
        rp_dim: Sketch width per tap.

    Returns:
        int64 column index array of length ``len(taps) * rp_dim``.
    """
    return np.concatenate([np.arange(t * rp_dim, (t + 1) * rp_dim) for t in sorted(taps)])


def build_memview(
    base: np.ndarray,
    mask: np.ndarray,
    n_tokens: np.ndarray,
    cols: np.ndarray | None,
    rung: str,
    name: str,
) -> MemView:
    """Build one ladder rung from the shared per-token memmap.

    Every rung is derived from the SAME per-clip tokens, so the nesting between
    L0 / L1 / L2 / L2p is exact. All operations are per-clip and label-free, so
    they are precomputed outside cross-validation and cannot leak.

    Args:
        base: ``[N, T_MAX, F_all]`` fp16 memmap of projected tokens.
        mask: ``[N, T_MAX]`` bool view mask (which tokens this view keeps).
        n_tokens: ``[N]`` valid token count per clip.
        cols: Column indices for the tap view, or ``None`` for all taps.
        rung: One of ``L0`` / ``L1`` / ``L2`` / ``L2p``.
        name: View name (for the cell id).

    Returns:
        A :class:`MemView`.
    """
    n = int(base.shape[0])
    pos = [np.where(mask[i])[0] for i in range(n)]
    lens = np.asarray([len(p) for p in pos], dtype=np.int32)
    if lens.min() < 1:
        raise SystemExit(f"[surplus] view {name} kept 0 tokens for some clip")
    f_dim = int(base.shape[2]) if cols is None else int(len(cols))

    # Zero-copy fast path: B_all/L2 over all taps IS the memmap itself.
    if rung == "L2" and cols is None and bool(np.all(lens == n_tokens)):
        return MemView(name=name, rung="L2", arr=base, lengths=lens, f_dim=f_dim)

    if rung == "L0":
        s = 1
    elif rung == "L1":
        s = int(min(L1_SLOTS, int(lens.min())))
    elif rung == "L2":
        s = int(lens.max())
    elif rung == "L2p":
        s = int(lens.max()) + 1
    else:
        raise ValueError(f"unknown rung {rung!r}")

    arr = np.zeros((n, s, f_dim), dtype=np.float16)
    out_len = np.zeros(n, dtype=np.int32)
    for i in range(n):
        p = pos[i]
        blk = np.asarray(base[i])[p]
        if cols is not None:
            blk = blk[:, cols]
        blk = blk.astype(np.float32)
        if rung == "L0":
            arr[i, 0] = blk.mean(axis=0)
            out_len[i] = 1
        elif rung == "L1":
            for j, b in enumerate(np.array_split(np.arange(len(p)), s)):
                if b.size:
                    arr[i, j] = blk[b].mean(axis=0)
            out_len[i] = s
        elif rung == "L2":
            arr[i, : len(p)] = blk
            out_len[i] = len(p)
        else:  # L2p — the dominance rung: L0's mean token prepended as slot 0
            arr[i, 0] = blk.mean(axis=0)
            arr[i, 1 : 1 + len(p)] = blk
            out_len[i] = len(p) + 1
    return MemView(name=name, rung=rung, arr=arr, lengths=out_len, f_dim=f_dim)


def shuffle_tokens(mem: MemView, seed: int = 1234) -> MemView:
    """Per-clip permutation of the valid slots — order-free bag-statistics control.

    Args:
        mem: Source view.
        seed: RNG seed.

    Returns:
        A new :class:`MemView` with each clip's valid slots permuted.
    """
    rng = np.random.default_rng(seed)
    arr = np.array(mem.arr, dtype=np.float16, copy=True)
    for i in range(arr.shape[0]):
        k = int(mem.lengths[i])
        arr[i, :k] = arr[i, rng.permutation(k)]
    return MemView(f"{mem.name}_shuf", mem.rung, arr, mem.lengths.copy(), mem.f_dim)


def project_memory(arr: np.ndarray, lengths: np.ndarray, name: str, f_out: int, seed: int):
    """Seeded RP of an arm-A token/chunk memory down to arm B's F (parameter parity).

    Args:
        arr: ``[N, S, F_in]`` fp16 memory.
        lengths: ``[N]`` valid slot counts.
        name: View name.
        f_out: Target width (768, so ``in_proj`` and ``n_params`` match arm B).
        seed: RNG seed for the projection.

    Returns:
        A :class:`MemView` at rung ``L2`` with width ``f_out``.
    """
    f_in = int(arr.shape[2])
    if f_in == f_out:
        return MemView(name, "L2", np.asarray(arr, dtype=np.float16), lengths, f_in)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((f_in, f_out), dtype=np.float32) / np.sqrt(f_out)
    out = np.zeros((arr.shape[0], arr.shape[1], f_out), dtype=np.float16)
    for i in range(arr.shape[0]):
        out[i] = (np.asarray(arr[i], dtype=np.float32) @ proj).astype(np.float16)
    return MemView(name, "L2", out, lengths, f_out)


def _sinusoidal_pe(s_max: int, d_model: int) -> np.ndarray:
    """Fixed sinusoidal positional encoding (no learned per-slot parameters).

    A learned ``[S, 256]`` table would hand L2 (S up to 2053) ~525k free params and
    break parameter parity across the ladder, so the table is fixed and only a single
    learnable scalar multiplies it.

    Args:
        s_max: Maximum slot count.
        d_model: Model width.

    Returns:
        float32 ``[s_max, d_model]``.
    """
    pos = np.arange(s_max, dtype=np.float64)[:, None]
    idx = np.arange(d_model // 2, dtype=np.float64)[None, :]
    denom = np.power(10000.0, 2.0 * idx / d_model)
    pe = np.zeros((s_max, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(pos / denom)
    pe[:, 1::2] = np.cos(pos / denom)
    return pe


def _make_head(f_dim: int, d_out: int, s_max: int, device):
    """Build the single head class used for EVERY cell (arm A and arm B, all rungs).

    Args:
        f_dim: Input feature width.
        d_out: Target width.
        s_max: Max slot count (for the fixed PE buffer).
        device: torch device.

    Returns:
        ``(module, n_params)``.
    """
    torch = _torch()
    import torch.nn as nn

    pe = torch.tensor(_sinusoidal_pe(s_max, D_MODEL))

    class Head(nn.Module):
        """Learned-query cross-attention readout with a mandatory padding mask."""

        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(f_dim, D_MODEL)
            self.pe_scale = nn.Parameter(torch.ones(1))
            self.register_buffer("pe", pe, persistent=False)
            self.q = nn.Parameter(torch.randn(N_QUERIES, D_MODEL) * 0.02)
            # dropout=0.0 ON PURPOSE. nn.MultiheadAttention drops POST-SOFTMAX attention
            # WEIGHTS: at L0 there is exactly one key (weight 1.0), so p=0.1 would zero the
            # entire context vector 10% of the time, while at L2 (S up to 2053) it is a
            # negligible perturbation. That noise gradient across the ladder would inflate
            # pooling_gain = cos(L2) - cos(L0), which is itself a reported verdict. The
            # Dropout(0.3) in `out` still regularizes, identically at every rung.
            self.attn = nn.MultiheadAttention(D_MODEL, N_HEADS, batch_first=True, dropout=0.0)
            self.norm = nn.LayerNorm(D_MODEL)
            self.out = nn.Sequential(
                nn.Linear(N_QUERIES * D_MODEL, 512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, d_out),
            )

        def forward(self, x, pad_mask):
            h = self.in_proj(x) + self.pe_scale * self.pe[: x.shape[1]].unsqueeze(0)
            q = self.q.unsqueeze(0).expand(x.shape[0], -1, -1)
            a, _ = self.attn(q, h, h, key_padding_mask=pad_mask, need_weights=False)
            return self.out(self.norm(a).reshape(x.shape[0], -1))

    net = Head().to(device)
    n_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
    return net, n_params


def _token_stats(arr: np.ndarray, rows: np.ndarray, lengths: np.ndarray):
    """Per-dim mean/std over TRAIN-fold NON-PAD tokens only (chunked fp32).

    The naive ``mem[tr].reshape(-1, F).mean(0)`` averages pad rows in, which is a
    bug at variable length; this accumulates only valid slots.

    Args:
        arr: ``[N, S, F]`` fp16 memory.
        rows: Absolute train rows.
        lengths: ``[N]`` valid slot counts.

    Returns:
        ``(mean [F], std [F])`` float32.
    """
    f_dim = int(arr.shape[2])
    tot = np.zeros(f_dim, dtype=np.float64)
    tot2 = np.zeros(f_dim, dtype=np.float64)
    cnt = 0
    for j in range(0, len(rows), 32):
        chunk = rows[j : j + 32]
        for r in chunk:
            k = int(lengths[r])
            blk = np.asarray(arr[r, :k], dtype=np.float32)
            tot += blk.sum(axis=0, dtype=np.float64)
            tot2 += (blk.astype(np.float64) ** 2).sum(axis=0)
            cnt += k
    mean = (tot / max(cnt, 1)).astype(np.float32)
    var = np.maximum(tot2 / max(cnt, 1) - mean.astype(np.float64) ** 2, 0.0)
    return mean, (np.sqrt(var).astype(np.float32) + 1e-6)


def _val_split(n_tr: int, fam_tr: np.ndarray | None, cv: str, rng) -> np.ndarray:
    """Indices (into the train fold) held out for early stopping, matched to the CV regime.

    Under ``cross_family`` the outer test folds hold out WHOLE families, so an i.i.d. val
    split — whose rows keep their four siblings in the head's training set — would select
    the checkpoint that best memorises family-specific structure, i.e. exactly what the
    outer test penalises. That bias is one-sided against arm B (RidgeCV/GCV has no
    analogous step) and conjunct (d) is what switches CONFIRMED vs FAMILY_LOCAL.

    Args:
        n_tr: Number of train-fold rows.
        fam_tr: Family label per train-fold row (or ``None``).
        cv: Outer CV regime (``within_family`` / ``cross_family``).
        rng: numpy Generator.

    Returns:
        int64 index array of validation positions within the train fold.
    """
    target = min(max(6, int(round(VAL_FRAC * n_tr))), n_tr - 1)
    if cv != "cross_family" or fam_tr is None:
        return rng.permutation(n_tr)[:target].astype(np.int64)
    fams = rng.permutation(np.unique(fam_tr))
    keep: list[int] = []
    for f in fams:
        pos = np.where(fam_tr == f)[0]
        if len(keep) + len(pos) > n_tr - 1:
            break
        keep.extend(pos.tolist())
        if len(keep) >= target:
            break
    if not keep:  # degenerate (1 family) -> fall back to the i.i.d. split
        return rng.permutation(n_tr)[:target].astype(np.int64)
    return np.asarray(sorted(keep), dtype=np.int64)


def _fit_head_fold(
    mem: MemView,
    abs_tr: np.ndarray,
    abs_te: np.ndarray,
    y_tr: np.ndarray,
    device: str,
    seeds: tuple[int, ...],
    max_epochs: int,
    patience: int,
    cv: str = "within_family",
    fam_tr: np.ndarray | None = None,
) -> dict:
    """Train the head on one fold for each seed; return seed-averaged predictions.

    Standardization of the memory is fit on TRAIN non-pad tokens only and the
    residual scaler on TRAIN rows only, so nothing leaks.

    Args:
        mem: The ladder rung to read.
        abs_tr: Absolute train row indices.
        abs_te: Absolute test row indices.
        y_tr: Train-fold residual targets ``[n_tr, d]``.
        device: torch device string.
        seeds: Seeds to average over.
        max_epochs: Max epochs per seed.
        patience: Early-stopping patience in epochs.
        cv: Outer CV regime (drives the early-stopping val split).
        fam_tr: Family label per train-fold row (for the group-aware val split).

    Returns:
        Dict with ``pred_te``, ``pred_tr``, ``pred_te_seeds``, ``steps_to_best``,
        ``best_val``, ``n_params``, ``converged``.
    """
    torch = _torch()
    import torch.nn as nn

    dev = torch.device(device)
    s_mean, s_std = _token_stats(mem.arr, abs_tr, mem.lengths)
    mu = torch.tensor(s_mean, device=dev)
    sd = torch.tensor(s_std, device=dev)
    y_mean = y_tr.mean(axis=0)
    y_std = y_tr.std(axis=0) + 1e-6

    x_tr = torch.from_numpy(np.asarray(mem.arr[abs_tr])).to(dev)
    x_te = torch.from_numpy(np.asarray(mem.arr[abs_te])).to(dev)
    len_tr = torch.tensor(np.asarray(mem.lengths)[abs_tr].astype(np.int64), device=dev)
    len_te = torch.tensor(np.asarray(mem.lengths)[abs_te].astype(np.int64), device=dev)
    slot = torch.arange(int(x_tr.shape[1]), device=dev)
    pad_tr = slot.unsqueeze(0) >= len_tr.unsqueeze(1)
    pad_te = slot[: x_te.shape[1]].unsqueeze(0) >= len_te.unsqueeze(1)
    yt = torch.tensor((y_tr - y_mean) / y_std, dtype=torch.float32, device=dev)

    def _std(x):
        return (x.float() - mu) / sd

    preds_te, preds_tr, steps, vals, n_params = [], [], [], [], 0
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        v_idx = _val_split(len(abs_tr), fam_tr, cv, rng)
        vi = torch.tensor(np.asarray(v_idx, dtype=np.int64), device=dev)
        ii = np.setdiff1d(np.arange(len(abs_tr)), v_idx)
        ii = rng.permutation(ii)

        net, n_params = _make_head(mem.f_dim, y_tr.shape[1], int(x_tr.shape[1]), dev)
        opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        lossf = nn.MSELoss()
        best_val, best_state, best_ep, bad = float("inf"), None, 0, 0
        for ep in range(max_epochs):
            net.train()
            order = rng.permutation(len(ii))
            for b0 in range(0, len(ii), BATCH_ROWS):
                bidx = torch.tensor(ii[order[b0 : b0 + BATCH_ROWS]].copy(), device=dev)
                opt.zero_grad()
                lossf(net(_std(x_tr[bidx]), pad_tr[bidx]), yt[bidx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vloss = float(lossf(net(_std(x_tr[vi]), pad_tr[vi]), yt[vi]).item())
            if vloss < best_val - 1e-5:
                best_val, best_ep, bad = vloss, ep + 1, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            p_te = net(_std(x_te), pad_te).cpu().numpy()
            p_tr = np.concatenate(
                [
                    net(_std(x_tr[a : a + 64]), pad_tr[a : a + 64]).cpu().numpy()
                    for a in range(0, len(abs_tr), 64)
                ]
            )
        preds_te.append(p_te * y_std + y_mean)
        preds_tr.append(p_tr * y_std + y_mean)
        steps.append(best_ep)
        vals.append(best_val)
    del x_tr, x_te
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "pred_te": np.mean(preds_te, axis=0),
        "pred_tr": np.mean(preds_tr, axis=0),
        "pred_te_seeds": preds_te,
        "steps_to_best": float(np.mean(steps)),
        "best_val": float(np.mean(vals)),
        "n_params": int(n_params),
        "converged": bool(max(steps) < max_epochs),
    }


# --------------------------------------------------------------------------- #
# Ridge feature specs (arm A + base) and the nested / residual protocol
# --------------------------------------------------------------------------- #
@dataclass
class RidgeSpec:
    """A ridge feature set: static blocks plus an optional in-fold TF-IDF+SVD block."""

    name: str
    blocks: tuple[str, ...] = ()
    tfidf: bool = False


_TFIDF_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _rows_key(a: np.ndarray) -> str:
    """Stable content hash of a row-index array (dtype-independent).

    Args:
        a: Index array.

    Returns:
        16-hex-char sha1 prefix.
    """
    return hashlib.sha1(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()[:16]


def _tfidf_svd(texts_tr: list[str], texts_te: list[str], seed: int = 0):
    """Word+char TF-IDF fit on TRAIN texts only, then TruncatedSVD to 256 dims.

    Args:
        texts_tr: Train-fold texts.
        texts_te: Test-fold texts.
        seed: SVD random state.

    Returns:
        ``(Xtr, Xte)`` float32 arrays.
    """
    from scipy import sparse
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50000)
    a_tr, a_te = vw.fit_transform(texts_tr), vw.transform(texts_te)
    b_tr, b_te = vc.fit_transform(texts_tr), vc.transform(texts_te)
    s_tr = sparse.hstack([a_tr, b_tr]).tocsr()
    s_te = sparse.hstack([a_te, b_te]).tocsr()
    nc = int(min(TFIDF_SVD_DIM, s_tr.shape[1] - 1, s_tr.shape[0] - 1))
    svd = TruncatedSVD(n_components=max(nc, 2), random_state=seed).fit(s_tr)
    return svd.transform(s_tr).astype(np.float32), svd.transform(s_te).astype(np.float32)


def _materialize(
    spec: RidgeSpec,
    feats: dict[str, np.ndarray],
    texts: list[str],
    abs_tr: np.ndarray,
    abs_te: np.ndarray,
    text_key: str = "",
):
    """Assemble a fold's ridge design matrices (TF-IDF fit on the train rows only).

    The TF-IDF/SVD block is LABEL-FREE (it is a function of the texts and of the train/test
    row split only), so it is memoized across cells and across the 36 label-shuffle draws,
    which all reuse the exact same folds. The fit is still train-rows-only, so the leakage
    boundary is unchanged.

    Args:
        spec: The feature set.
        feats: Static feature blocks keyed by name.
        texts: Per-row text (for the in-fold TF-IDF arm).
        abs_tr: Absolute train rows.
        abs_te: Absolute test rows.
        text_key: Identity of the ``texts`` list (part of the memo key; two different
            text lists can share absolute row indices, e.g. the ceiling subset).

    Returns:
        ``(Xtr, Xte)`` float32 arrays (possibly width 0 -> mean-predictor floor).
    """
    parts_tr, parts_te = [], []
    for b in spec.blocks:
        parts_tr.append(feats[b][abs_tr])
        parts_te.append(feats[b][abs_te])
    if spec.tfidf:
        ck = (text_key, _rows_key(abs_tr), _rows_key(abs_te))
        hit = _TFIDF_CACHE.get(ck)
        if hit is None:
            hit = _tfidf_svd([texts[i] for i in abs_tr], [texts[i] for i in abs_te])
            _TFIDF_CACHE[ck] = hit
        t_tr, t_te = hit
        parts_tr.append(t_tr)
        parts_te.append(t_te)
    if not parts_tr:
        return (
            np.zeros((len(abs_tr), 0), dtype=np.float32),
            np.zeros((len(abs_te), 0), dtype=np.float32),
        )
    return (
        np.hstack(parts_tr).astype(np.float32),
        np.hstack(parts_te).astype(np.float32),
    )


def _inner_folds(fam: np.ndarray, idx: np.ndarray, cv: str, n_splits: int = 4):
    """Inner folds mirroring the outer CV regime (for the OOF residual).

    Args:
        fam: Family labels of the outer-train rows.
        idx: Instance ids of the outer-train rows.
        cv: ``within_family`` or ``cross_family``.
        n_splits: Groups for the cross-family regime.

    Returns:
        List of ``(tr, te)`` index arrays into the outer-train subarray.
    """
    if cv == "within_family":
        return run_all._within_family_folds(fam, idx)
    return run_all._group_kfold_folds(fam, n_splits)


@dataclass
class CellCtx:
    """Everything a cell evaluation needs that is constant across cells."""

    feats: dict[str, np.ndarray]
    texts: list[str]
    families: np.ndarray
    idxs: np.ndarray
    device: str
    seeds: tuple[int, ...] = SEEDS
    max_epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    ridge_cache: dict = field(default_factory=dict)
    text_key: str = ""

    def __post_init__(self) -> None:
        """Hash the text list once so the label-free TF-IDF memo cannot collide."""
        h = hashlib.sha1()
        h.update(str(len(self.texts)).encode())
        for t in self.texts:
            h.update(b"\x00")
            h.update(t.encode("utf-8", "ignore"))
        self.text_key = h.hexdigest()[:16]


def ridge_stage(
    ctx: CellCtx,
    spec: RidgeSpec,
    y_full: np.ndarray,
    y_name: str,
    rows: np.ndarray,
    folds: list,
    cv: str,
    row_set: str,
) -> dict:
    """Fit the ridge stage of the nested protocol (memoized across rungs/views).

    Per outer fold: an INNER out-of-fold ridge prediction on the train rows (so the
    residual handed to the head is not the ~noise in-sample residual of a 2560-d fit
    over 400 rows), plus a full-train fit predicting the test rows.

    Args:
        ctx: Shared context.
        spec: Ridge feature set.
        y_full: Global target array.
        y_name: Target name (cache key).
        rows: Row subset (absolute indices).
        folds: Outer folds (indices into ``rows``).
        cv: Outer CV regime.
        row_set: Row-set name (cache key).

    Returns:
        Dict with ``pred`` (OOF test predictions over ``rows``), ``resid``
        (per-fold train residuals), ``train_pred`` and ``cos``.
    """
    # The memo key MUST pin the actual rows and folds, not just their label: `resid` is a
    # list indexed positionally by outer fold, and equal fold sizes would make a label
    # collision (two different row subsets sharing a `row_set` tag) silently pair fold i's
    # residuals with fold j's train rows.
    key = (
        spec.name,
        y_name,
        row_set,
        cv,
        _rows_key(rows),
        len(folds),
        tuple(_rows_key(te) for _, te in folds),
    )
    if key in ctx.ridge_cache:
        return ctx.ridge_cache[key]
    y = y_full[rows]
    pred = np.zeros_like(y, dtype=np.float64)
    train_sum = np.zeros_like(y, dtype=np.float64)
    train_cnt = np.zeros(len(rows), dtype=np.float64)
    resid: list[np.ndarray] = []
    empty = not spec.blocks and not spec.tfidf
    for tr, te in folds:
        abs_tr, abs_te = rows[tr], rows[te]
        if empty:
            mu = y[tr].mean(axis=0, keepdims=True)
            pred[te] = np.repeat(mu, len(te), axis=0)
            train_sum[tr] += np.repeat(mu, len(tr), axis=0)
            train_cnt[tr] += 1.0
            resid.append(y[tr] - mu)
            continue
        x_tr, x_te = _materialize(spec, ctx.feats, ctx.texts, abs_tr, abs_te, ctx.text_key)
        pred[te] = run_all._ridge_probe(x_tr, y[tr], x_te)
        train_sum[tr] += run_all._ridge_probe(x_tr, y[tr], x_tr)
        train_cnt[tr] += 1.0
        oof = np.zeros_like(y[tr], dtype=np.float64)
        for i_tr, i_te in _inner_folds(ctx.families[abs_tr], ctx.idxs[abs_tr], cv):
            xi_tr, xi_te = _materialize(
                spec, ctx.feats, ctx.texts, abs_tr[i_tr], abs_tr[i_te], ctx.text_key
            )
            oof[i_te] = run_all._ridge_probe(xi_tr, y[tr][i_tr], xi_te)
        resid.append(y[tr] - oof)
    out = {
        "pred": pred,
        "train_sum": train_sum,
        "train_cnt": train_cnt,
        "resid": resid,
        "cos": float(run_all._cos_rows(pred, y).mean()),
    }
    ctx.ridge_cache[key] = out
    return out


def eval_cell(
    ctx: CellCtx,
    *,
    cell_id: str,
    role: str,
    spec: RidgeSpec | None,
    mem: MemView | None,
    y_full: np.ndarray,
    y_name: str,
    rows: np.ndarray,
    folds: list,
    cv: str,
    row_set: str,
    split: str = "all",
) -> dict:
    """Evaluate one cell of the design under the nested/residual protocol.

    ``pred = ridge(spec)  +  head(mem)`` where the head is trained on the ridge stage's
    out-of-fold residual. With ``mem=None`` the cell is ridge-only; with ``spec=None``
    the head predicts the raw target (used by the synthetic controls).

    Args:
        ctx: Shared context.
        cell_id: Pre-registered cell id.
        role: ``primary`` / ``secondary`` / ``control`` / ``synthetic`` / ...
        spec: Ridge feature set, or ``None`` for a head-only cell.
        mem: Head memory, or ``None`` for a ridge-only cell.
        y_full: Global target array.
        y_name: Target name.
        rows: Row subset.
        folds: Outer folds (indices into ``rows``).
        cv: Outer CV regime.
        row_set: Row-set name.
        split: Split label for the report.

    Returns:
        A results row (schema per the spec) with ``_cos_rows`` attached.
    """
    y = y_full[rows]
    fam = ctx.families[rows]
    if spec is not None:
        stage = ridge_stage(ctx, spec, y_full, y_name, rows, folds, cv, row_set)
        pred = np.array(stage["pred"], dtype=np.float64)
        train_sum = np.array(stage["train_sum"], dtype=np.float64)
        train_cnt = np.array(stage["train_cnt"], dtype=np.float64)
    else:
        stage = None
        pred = np.zeros_like(y, dtype=np.float64)
        train_sum = np.zeros_like(y, dtype=np.float64)
        train_cnt = np.zeros(len(rows), dtype=np.float64)

    steps, vals, n_params, converged = 0.0, 0.0, 0, True
    per_seed = None
    if mem is not None:
        if stage is not None and len(stage["resid"]) != len(folds):
            raise SystemExit(
                f"[surplus] {cell_id}: cached ridge stage has {len(stage['resid'])} folds "
                f"but this cell has {len(folds)} — residual/fold misalignment"
            )
        per_seed = [np.zeros_like(y, dtype=np.float64) for _ in ctx.seeds]
        for fi, (tr, te) in enumerate(folds):
            resid_tr = stage["resid"][fi] if stage is not None else y[tr]
            if len(resid_tr) != len(tr):
                raise SystemExit(
                    f"[surplus] {cell_id}: fold {fi} residual has {len(resid_tr)} rows "
                    f"but the fold has {len(tr)} train rows"
                )
            fit = _fit_head_fold(
                mem,
                rows[tr],
                rows[te],
                np.asarray(resid_tr, dtype=np.float64),
                ctx.device,
                ctx.seeds,
                ctx.max_epochs,
                ctx.patience,
                cv=cv,
                fam_tr=fam[tr],
            )
            pred[te] = pred[te] + fit["pred_te"]
            train_sum[tr] += fit["pred_tr"]
            if stage is None:
                train_cnt[tr] += 1.0
            for si, p in enumerate(fit["pred_te_seeds"]):
                base_te = stage["pred"][te] if stage is not None else 0.0
                per_seed[si][te] = base_te + p
            steps += fit["steps_to_best"] / len(folds)
            vals += fit["best_val"] / len(folds)
            n_params = fit["n_params"]
            converged = converged and fit["converged"]

    train_pred = train_sum / np.maximum(train_cnt, 1.0)[:, None]
    cos_rows = run_all._cos_rows(pred, y)
    top1, top5, r2s = [], [], []
    for _, te in folds:
        m = run_all._metrics(pred[te], y[te])
        top1.append(m["top1"])
        top5.append(m["top5"])
        r2s.append(m["r2"])
    cos_per_seed = [float(run_all._cos_rows(p, y).mean()) for p in per_seed] if per_seed else []
    return {
        "cell_id": cell_id,
        "role": role,
        "ridge_features": spec.name if spec is not None else "none",
        "head_memory": mem.name if mem is not None else "none",
        "region": mem.name.replace("B_", "") if mem is not None else "none",
        "rung": mem.rung if mem is not None else "ridge",
        "S_max": mem.s_max if mem is not None else 0,
        "F": mem.f_dim if mem is not None else 0,
        "readout": "head" if mem is not None else "ridge",
        "n_params": int(n_params),
        "target": y_name,
        "row_set": row_set,
        "split": split,
        "cv": cv,
        "n": int(len(rows)),
        "n_families": int(len(np.unique(fam))),
        "seeds": list(ctx.seeds) if mem is not None else [],
        "cos": float(cos_rows.mean()),
        "cos_per_seed": cos_per_seed,
        "cos_sd_seeds": float(np.std(cos_per_seed)) if cos_per_seed else 0.0,
        "train_cos": float(run_all._cos_rows(train_pred, y).mean()),
        "r2": float(np.nanmean(r2s)),
        "top1": float(np.mean(top1)),
        "top5": float(np.mean(top5)),
        "chance_top1": float(np.mean([1.0 / max(len(te), 1) for _, te in folds])),
        "steps_to_best": float(steps),
        "best_val_loss": float(vals),
        "converged": bool(converged),
        "flags": [] if converged else ["NOT_CONVERGED"],
        "_cos_rows": cos_rows,
    }


def mlp_cell(
    ctx: CellCtx,
    *,
    cell_id: str,
    role: str,
    spec: RidgeSpec,
    y_full: np.ndarray,
    y_name: str,
    rows: np.ndarray,
    folds: list,
    cv: str,
    row_set: str,
    split: str = "all",
) -> dict:
    """NONLINEAR (``run_all._mlp_probe``) readout over a ridge feature set — arm-A parity.

    Without this every arm-A cell is a LINEAR map while arm B gets a 2M-parameter attention
    head, so any nonlinearity in features -> target would be scored as "surplus". These
    cells feed ``A_ORACLE`` (conjunct b'), which the spec defines over ridge AND MLP.

    Args:
        ctx: Shared context.
        cell_id: Cell id.
        role: Row role.
        spec: Ridge feature set (materialized identically to the ridge cells).
        y_full: Global target array.
        y_name: Target name.
        rows: Row subset.
        folds: Outer folds (indices into ``rows``).
        cv: Outer CV regime.
        row_set: Row-set name.
        split: Split label.

    Returns:
        A results row with ``_cos_rows`` attached.
    """
    y = y_full[rows]
    fam = ctx.families[rows]
    pred = np.zeros_like(y, dtype=np.float64)
    train_sum = np.zeros_like(y, dtype=np.float64)
    train_cnt = np.zeros(len(rows), dtype=np.float64)
    for tr, te in folds:
        x_tr, x_te = _materialize(spec, ctx.feats, ctx.texts, rows[tr], rows[te], ctx.text_key)
        if x_tr.shape[1] == 0:
            mu = y[tr].mean(axis=0, keepdims=True)
            pred[te] = np.repeat(mu, len(te), axis=0)
            train_sum[tr] += np.repeat(mu, len(tr), axis=0)
        else:
            # one fit, predicting test THEN train, so train_cos costs nothing extra
            both = run_all._mlp_probe(x_tr, y[tr], np.vstack([x_te, x_tr]), ctx.device)
            pred[te] = both[: len(te)]
            train_sum[tr] += both[len(te) :]
        train_cnt[tr] += 1.0
    cos_rows = run_all._cos_rows(pred, y)
    top1, top5, r2s = [], [], []
    for _, te in folds:
        m = run_all._metrics(pred[te], y[te])
        top1.append(m["top1"])
        top5.append(m["top5"])
        r2s.append(m["r2"])
    return {
        "cell_id": cell_id,
        "role": role,
        "ridge_features": spec.name,
        "head_memory": "none",
        "region": "none",
        "rung": "mlp",
        "S_max": 0,
        "F": 0,
        "readout": "mlp",
        "n_params": 0,
        "target": y_name,
        "row_set": row_set,
        "split": split,
        "cv": cv,
        "n": int(len(rows)),
        "n_families": int(len(np.unique(fam))),
        "seeds": [],
        "cos": float(cos_rows.mean()),
        "cos_per_seed": [],
        "cos_sd_seeds": 0.0,
        "train_cos": float(
            run_all._cos_rows(train_sum / np.maximum(train_cnt, 1.0)[:, None], y).mean()
        ),
        "r2": float(np.nanmean(r2s)),
        "top1": float(np.mean(top1)),
        "top5": float(np.mean(top5)),
        "chance_top1": float(np.mean([1.0 / max(len(te), 1) for _, te in folds])),
        "steps_to_best": 0.0,
        "best_val_loss": 0.0,
        "converged": True,
        "flags": [],
        "_cos_rows": cos_rows,
    }


# --------------------------------------------------------------------------- #
# Family-level inference
# --------------------------------------------------------------------------- #
def family_inference(d_rows: np.ndarray, families: np.ndarray, seed: int = 4242) -> dict:
    """Cluster bootstrap + sign-flip permutation + realized ICC / ESS / MDE.

    The 5 siblings of a family are dependent, so a naive 500-row t-test inflates
    significance by ~sqrt(1 + 4*ICC); every headline interval is family-clustered.

    Args:
        d_rows: Per-clip paired difference (e.g. ``cos_i(AB) - cos_i(A)``).
        families: Family label per clip.
        seed: RNG seed.

    Returns:
        Dict with ``d_mean``, ``d_sd``, ``icc_family``, ``ess``, ``se``, ``mde_80``,
        ``ci95``, ``p_signflip`` and the draw counts.
    """
    rng = np.random.default_rng(seed)
    fams = np.unique(families)
    groups = [d_rows[families == f] for f in fams]
    fam_means = np.array([g.mean() for g in groups])
    k = float(np.mean([len(g) for g in groups]))
    n = int(len(d_rows))
    grand = float(d_rows.mean())
    ms_b = float(np.sum([len(g) * (g.mean() - grand) ** 2 for g in groups]) / max(len(fams) - 1, 1))
    ms_w = float(np.sum([((g - g.mean()) ** 2).sum() for g in groups]) / max(n - len(fams), 1))
    icc = (ms_b - ms_w) / (ms_b + (k - 1) * ms_w) if (ms_b + (k - 1) * ms_w) > 0 else 0.0
    icc = float(min(max(icc, 0.0), 1.0))
    ess = float(n / (1.0 + (k - 1) * icc))
    sd = float(np.std(d_rows, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(max(ess, 1.0))
    # Cluster bootstrap: resample WHOLE families with replacement. The size-weighted
    # family means equal the mean of the resampled rows, so this is exactly vectorized.
    sizes = np.array([len(g) for g in groups], dtype=np.float64)
    draw = rng.integers(0, len(groups), size=(BOOT_DRAWS, len(groups)))
    boot = (sizes[draw] * fam_means[draw]).sum(axis=1) / sizes[draw].sum(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(SIGNFLIP_DRAWS, len(fam_means)))
    null_means = (signs * fam_means[None, :]).mean(axis=1)
    p = float((np.abs(null_means) >= abs(fam_means.mean())).mean())
    return {
        "d_mean": grand,
        "d_sd": sd,
        "icc_family": icc,
        "ess": ess,
        "se": float(se),
        "mde_80": float(2.8 * se),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "bootstrap_draws": BOOT_DRAWS,
        "p_signflip": p,
        "signflip_draws": SIGNFLIP_DRAWS,
    }


def within_family_shuffle(y: np.ndarray, families: np.ndarray, rng) -> np.ndarray:
    """Permute target rows only among the 5 instances of the SAME family.

    A global shuffle is too easy here because ``prompt_siglip`` already carries
    family identity, so the pre-registered primary null is within-family.

    Args:
        y: Target array.
        families: Family label per row.
        rng: numpy Generator.

    Returns:
        A row-permuted copy of ``y``.
    """
    out = np.array(y, copy=True)
    for f in np.unique(families):
        rows = np.where(families == f)[0]
        out[rows] = y[rows[rng.permutation(len(rows))]]
    return out


# --------------------------------------------------------------------------- #
# Phase 1 — arm A (text). A must NOT be strawmanned: answers are p50 2309 chars,
# so a bare 64-token SigLIP encode sees ~4% of a p90 answer.
# --------------------------------------------------------------------------- #
def _chunks(text: str, words: int = A_CHUNK_WORDS, overlap: int = A_CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping whitespace-word chunks (uncapped-text fix for SigLIP).

    Args:
        text: Source text.
        words: Words per chunk.
        overlap: Word overlap between consecutive chunks.

    Returns:
        List of chunk strings (at least one).
    """
    toks = text.split()
    if not toks:
        return [" "]
    step = max(words - overlap, 1)
    out = [" ".join(toks[i : i + words]) for i in range(0, len(toks), step)]
    return out[:A_CHUNK_MAX] or [" "]


def _siglip_many(enc, texts: list[str], batch: int = 64) -> np.ndarray:
    """Batched SigLIP text encoding.

    Args:
        enc: An ``encode_targets.Encoders`` instance.
        texts: Texts to encode.
        batch: Batch size.

    Returns:
        float32 ``[len(texts), 768]``.
    """
    out = []
    for i in range(0, len(texts), batch):
        out.append(enc.siglip_text(texts[i : i + batch]))
    return np.vstack(out).astype(np.float32)


def _chunked_arm(enc, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode every text as overlapping chunks -> (mean|max) vector + a chunk memory.

    Args:
        enc: SigLIP encoder bundle.
        texts: Per-clip text.

    Returns:
        ``(vec [N, 1536], mem [N, S, 768] fp16, lengths [N])``.
    """
    per = [_chunks(t) for t in texts]
    flat = [c for chunks in per for c in chunks]
    emb = _siglip_many(enc, flat)
    s_max = max(len(c) for c in per)
    mem = np.zeros((len(texts), s_max, emb.shape[1]), dtype=np.float16)
    lens = np.zeros(len(texts), dtype=np.int32)
    vec = np.zeros((len(texts), 2 * emb.shape[1]), dtype=np.float32)
    off = 0
    for i, chunks in enumerate(per):
        block = emb[off : off + len(chunks)]
        off += len(chunks)
        mem[i, : len(chunks)] = block.astype(np.float16)
        lens[i] = len(chunks)
        vec[i] = np.concatenate([block.mean(axis=0), block.max(axis=0)])
    return vec, mem, lens


def _qwen_self_encode(texts: list[str], device: str, out_path: Path, force: bool):
    """A5: frozen Qwen3-VL-8B TEXT-ONLY self-encode through the SAME taps + SAME RP.

    Same model, same tap layers, same random projection, same head, same F as arm B —
    which deletes the "arm A was handicapped by a cross-model embedding space" objection.
    Non-fatal: any failure returns ``None`` and the caller stamps ``ARM_A5_MISSING``.

    Args:
        texts: Span-matched text per clip (the tokens arm B's B_gen view actually holds).
        device: torch device string.
        out_path: fp16 memmap path for the token memory.
        force: Rebuild even if the memmap exists.

    Returns:
        ``(mem [N, A5_TAIL, 2048] fp16, lengths [N])`` or ``None``.
    """
    n = len(texts)
    n_taps = len(TAP_LAYERS_EXPECTED)
    f_all = n_taps * RP_DIM
    len_path = out_path.with_suffix(".lens.npy")
    if not force and out_path.is_file() and len_path.is_file():
        # A5's whole fairness role is "same model, same taps, SAME R[l], same head" as arm
        # B. The filename carries the config hash (which pins rp_seed/taps/cache_root), but
        # still validate the shape: a memmap from a different clip set would either
        # IndexError or silently misalign arm A's strongest block against the targets.
        mem = np.load(out_path, mmap_mode="r")
        lens = np.load(len_path)
        if mem.shape == (n, A5_TAIL, f_all) and len(lens) == n:
            print(f"[surplus] reusing {out_path.name}", flush=True)
            return mem, lens
        print(
            f"[surplus] {out_path.name} shape {mem.shape} != "
            f"{(n, A5_TAIL, f_all)} -> rebuilding A5",
            flush=True,
        )
        del mem
    try:
        torch = _torch()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        model = (
            Qwen3VLForConditionalGeneration.from_pretrained(QWEN_MODEL_ID, dtype=torch.bfloat16)
            .to(device)
            .eval()
        )
        proc = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
        mats = rp_matrices(RP_SEED, n_taps, D_VLM, RP_DIM)
        mem = np.lib.format.open_memmap(
            out_path, mode="w+", dtype=np.float16, shape=(n, A5_TAIL, f_all)
        )
        lens = np.zeros(n, dtype=np.int32)
        t0 = time.time()
        for i, txt in enumerate(texts):
            msgs = [{"role": "user", "content": [{"type": "text", "text": txt or " "}]}]
            inp = proc.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
                return_tensors="pt",
            ).to(device)
            inp.pop("token_type_ids", None)
            with torch.no_grad():
                out = model(**inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            if hs is None or len(hs) <= max(TAP_LAYERS_EXPECTED):
                raise RuntimeError(
                    f"A5: model returned {0 if hs is None else len(hs)} hidden states, "
                    f"need > {max(TAP_LAYERS_EXPECTED)} to match arm B's taps"
                )
            blocks = []
            for j, lay in enumerate(TAP_LAYERS_EXPECTED):
                x = hs[lay][0].float().cpu().numpy()[-A5_TAIL:]
                blocks.append(x @ mats[j])
            arr = np.hstack(blocks).astype(np.float16)
            mem[i, : arr.shape[0]] = arr
            lens[i] = int(arr.shape[0])
            if (i + 1) % 50 == 0:
                print(
                    f"[surplus] A5 self-encode {i + 1}/{n} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
        mem.flush()
        np.save(len_path, lens)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return np.load(out_path, mmap_mode="r"), lens
    except Exception as exc:  # noqa: BLE001 - A5 is best-effort by design
        warnings.warn(f"[surplus] A5 qwen self-encode unavailable: {exc}")
        return None


def _bge_encode(texts: list[str], device: str):
    """A7 (optional, best-effort): BGE-large CLS embedding of the full text.

    Args:
        texts: Per-clip text.
        device: torch device string.

    Returns:
        float32 ``[N, 1024]`` or ``None`` on any failure.
    """
    try:
        torch = _torch()
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(BGE_ID)
        mdl = AutoModel.from_pretrained(BGE_ID).to(device).eval()
        out = []
        for i in range(0, len(texts), 16):
            batch = [t or " " for t in texts[i : i + 16]]
            inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
                device
            )
            with torch.no_grad():
                h = mdl(**inp).last_hidden_state[:, 0]
            out.append(h.float().cpu().numpy())
        del mdl
        return np.vstack(out).astype(np.float32)
    except Exception as exc:  # noqa: BLE001 - optional arm
        warnings.warn(f"[surplus] A7 bge unavailable: {exc}")
        return None


def build_text_arms(
    tm: TokenMemory,
    clip_ids: list[str],
    gen_json: dict[str, dict],
    out_dir: Path,
    device: str,
    enable_bge: bool,
    force: bool,
) -> dict:
    """Build every arm-A feature block (plus the two arm-A head memories).

    The span-matched text is derived from the cache's OWN ``answer_text`` (never from
    ``solve_rate_generations.json``, whose answers come from DIFFERENT prompts — using
    them for the matched arm would make the head-to-head measure prompt difference
    rather than representation difference). The differently-prompted generations enter
    only as the deliberately stronger A6 upper bound.

    Args:
        tm: The Phase-0 token memory (source of ``answer_text`` / ``think_text``).
        clip_ids: Row-aligned clip ids.
        gen_json: ``solve_rate_generations.json`` keyed by clip_id.
        out_dir: Output dir.
        device: torch device string.
        enable_bge: Attempt the optional A7 arm (needs network).
        force: Rebuild cached artifacts.

    Returns:
        Dict with ``feats`` (static blocks), ``mems`` (arm-A head memories),
        ``texts_full`` (for the in-fold TF-IDF arm), ``available`` and ``flags``.
    """
    n = len(clip_ids)
    ans = tm.texts["answer_text"]
    think = tm.texts["think_text"]
    flags: list[str] = []

    # span-matched text == exactly the tokens B_gen's cached window holds.
    # Build into a LOCAL and only publish it once the loop completes: a mid-loop failure
    # must not leave a short list (every other block is [n, ...] and the fold indexing
    # would IndexError deep inside the CV).
    t_matched = list(ans)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
        matched: list[str] = []
        for i in range(n):
            ids = tok(ans[i] or " ", add_special_tokens=False).input_ids
            k = min(int(tm.num_answer[i]) if tm.num_answer[i] > 0 else len(ids), 768)
            matched.append(tok.decode(ids[-max(k, 1) :]) if ids else " ")
        if len(matched) != n:
            raise RuntimeError(f"span-match produced {len(matched)} of {n} rows")
        t_matched = matched
    except Exception as exc:  # noqa: BLE001 - fall back to the raw answer text
        warnings.warn(f"[surplus] tokenizer span-match unavailable ({exc}); using answer_text")
        flags.append("SPAN_MATCH_APPROX")

    t_full = [f"{think[i]}\n{ans[i]}".strip() or " " for i in range(n)]
    t_end = [
        (
            f"{gen_json.get(clip_ids[i], {}).get('endstate_answer', '')} "
            f"{gen_json.get(clip_ids[i], {}).get('endstate_caption', '')}"
        ).strip()
        or " "
        for i in range(n)
    ]

    enc = encode_targets.Encoders(device=device)
    feats: dict[str, np.ndarray] = {}
    mems: dict[str, MemView] = {}
    available: list[str] = []

    feats["A1"] = _siglip_many(enc, t_matched)
    available.append("A1")
    a2_vec, a2_mem, a2_len = _chunked_arm(enc, t_full)
    feats["A2"] = a2_vec
    mems["A2_chunkmem"] = project_memory(a2_mem, a2_len, "A2_chunkmem", 768, seed=91)
    available.append("A2")
    feats["A6"] = _chunked_arm(enc, t_end)[0]
    available.append("A6")
    del enc
    if device.startswith("cuda"):
        _torch().cuda.empty_cache()

    # Config-hashed A5 filename (spec §2 makes the hash mandatory on EVERY memmap): the
    # arm-B hash pins cache_root/taps/rp_dim/rp_seed/t_max; add the model, the tail length
    # and a digest of the span-matched texts so a stale A5 can never survive an --rp-seed
    # change (which rebuilds B) and silently break the shared-projection parity claim.
    a5_hash = hashlib.sha256(
        json.dumps(
            {
                "build": tm.meta.get("config_hash", ""),
                "model": QWEN_MODEL_ID,
                "tail": A5_TAIL,
                "rp_dim": RP_DIM,
                "rp_seed": RP_SEED,
                "taps": list(TAP_LAYERS_EXPECTED),
                "n": n,
                "texts": hashlib.sha256("\n".join(t_matched).encode("utf-8", "ignore")).hexdigest(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:12]
    a5_path = out_dir / f"mem_text_a5_t{len(TAP_LAYERS_EXPECTED)}_rp{RP_DIM}_{a5_hash}.npy"
    a5 = _qwen_self_encode(t_matched, device, a5_path, force)
    if a5 is None:
        flags.append("ARM_A5_MISSING")
    else:
        a5_mem, a5_len = a5
        rows_mean = np.zeros((n, a5_mem.shape[2]), dtype=np.float32)
        for i in range(n):
            k = max(int(a5_len[i]), 1)
            rows_mean[i] = np.asarray(a5_mem[i, :k], dtype=np.float32).mean(axis=0)
        feats["A5"] = rows_mean
        mems["A5_tokenmem"] = project_memory(a5_mem, a5_len, "A5_tokenmem", 768, seed=92)
        available.append("A5")

    if enable_bge:
        bge = _bge_encode(t_full, device)
        if bge is None:
            flags.append("ARM_A7_MISSING")
        else:
            feats["A7"] = bge
            available.append("A7")
    else:
        flags.append("ARM_A7_MISSING")
    available.append("A3")  # in-fold TF-IDF+SVD; no precomputed block
    return {
        "feats": feats,
        "mems": mems,
        "texts_full": t_full,
        "texts_matched": t_matched,
        "available": sorted(available),
        "flags": flags,
    }


# --------------------------------------------------------------------------- #
# Verdict (hard-coded decision table) + report
# --------------------------------------------------------------------------- #
def decide(dec: dict, gates: dict, nulls: dict, inf: dict) -> dict:
    """Apply the pre-registered decision table. No cell outside PREREG can change it.

    Args:
        dec: Decision scalars (cosines, surplus, pooling gain, ...).
        gates: Gate outcomes from §8.
        nulls: Label-shuffle null summaries.
        inf: Family-level inference stats.

    Returns:
        ``dec`` extended with ``verdict``, ``verdict_conjuncts``, ``pooling_verdict``,
        ``relationship``, ``localization``, ``extra_stamps``, ``headline`` and
        ``licensed_claim``.
    """
    surplus = dec["surplus"]
    ci_low, ci_high = inf["ci95"]
    stamps: list[str] = []

    # (c) The shuffle null is the ONLY capacity correction for the head's 2M free params.
    # With 0 (or a handful of) draws a p95 is meaningless, so the conjunct is UNAVAILABLE
    # — never silently "surplus > 0.0".
    n_null = int(nulls["within_family"].get("n_draws", 0))
    nulls_ok = n_null >= MIN_NULL_DRAWS
    if not nulls_ok:
        stamps.append("NULLS_TRUNCATED")
    # The observed AB cosine is a 3-seed ensemble while each null draw is 1 seed; compare
    # like with like (arm A is a deterministic ridge, so only the head side needs matching).
    surplus_sm = dec.get("surplus_seed_matched", surplus)
    c_shuffle = bool(nulls_ok and surplus_sm > nulls["within_family"]["surplus_p95"])

    # (d) tri-state: a cross-family cell that was never RUN is not a cross-family cell that
    # DISAGREED. `SURPLUS_FAMILY_LOCAL` is a substantive claim and must not be issued for a
    # missing measurement.
    s_cross = dec.get("surplus_cross_family", float("nan"))
    cross_measured = bool(np.isfinite(s_cross))
    if not cross_measured:
        stamps.append("CROSS_FAMILY_NOT_MEASURED")
    d_cross = (
        bool(np.sign(s_cross) == np.sign(surplus) and surplus != 0.0) if cross_measured else None
    )

    conj = {
        "a_ci_p": bool(ci_low > 0.0 and inf["p_signflip"] < 0.05),
        "b_eps": bool(surplus >= COS_EPS),
        "b_prime_oracle": bool(dec["surplus_vs_oracle"] >= COS_EPS),
        "c_shuffle": c_shuffle,
        "d_crossfamily_sign": d_cross,
        "e_gates": bool(
            gates["synth_mean_pass"]
            and gates["synth_quartile_pass"]
            and gates["synth_max_pass"]
            and gates["dominance_L2p_ge_L0"]
            and gates["dominance_nested"]
        ),
    }
    dom_ok = gates["dominance_L2p_ge_L0"] and gates["dominance_nested"]
    synth_ok = gates["synth_mean_pass"] and gates["synth_quartile_pass"] and gates["synth_max_pass"]
    flat = gates["learning_curve"]["flat_by_250"]

    if not dom_ok or surplus < -COS_EPS:
        verdict = "OPTIMIZATION_FAILURE"
    elif not synth_ok:
        verdict = "INSTRUMENT_UNDERPOWERED"
    elif all(conj[k] for k in ("a_ci_p", "b_eps", "b_prime_oracle", "c_shuffle", "e_gates")):
        if d_cross is True:
            verdict = "SURPLUS_CONFIRMED"
        elif d_cross is False:
            verdict = "SURPLUS_FAMILY_LOCAL"
        else:
            verdict = "INCONCLUSIVE_UNDERPOWERED"
    elif (
        ci_high < COS_EPS
        and synth_ok
        and dom_ok
        and flat
        and gates["mde_ok"]
        and gates["b_fit_adequate"]
    ):
        verdict = "NO_SURPLUS"
    else:
        verdict = "INCONCLUSIVE_UNDERPOWERED"

    pg = dec["pooling_gain_L2_minus_L0"]
    pg_ci = dec.get("pooling_ci95", [pg, pg])
    if pg > COS_EPS and pg_ci[0] > 0:
        pool = "POOLING_WAS_BOTTLENECK"
    elif pg_ci[1] < COS_EPS:
        pool = "POOLING_NOT_BOTTLENECK"
    else:
        pool = "POOLING_INCONCLUSIVE"

    conv = dec["converse"]
    if surplus >= COS_EPS and conv >= COS_EPS:
        rel = "complementary"
    elif surplus >= COS_EPS:
        rel = "hidden_dominant"
    elif conv >= COS_EPS:
        rel = "text_dominant"
    else:
        rel = "redundant"

    loc_img = dec.get("surplus_B_img", float("nan")) >= COS_EPS
    loc_gen = dec.get("surplus_B_gen", float("nan")) >= COS_EPS
    localization = (
        "both"
        if (loc_img and loc_gen)
        else "perceptual"
        if loc_img
        else "reasoning"
        if loc_gen
        else "none"
    )

    if surplus >= COS_EPS and dec.get("surplus_vs_A6", surplus) < COS_EPS:
        stamps.append("BEATEN_BY_BETTER_PROMPTED_TEXT")
    if not gates["learning_curve"]["flat_by_250"] and verdict != "SURPLUS_CONFIRMED":
        stamps.append("SAMPLE_LIMITED")
    if pool == "POOLING_NOT_BOTTLENECK":
        stamps.append("POOLING_PREMISE_CLOSED")
    # A "surplus" that evaporates once the log-token-count features are in BOTH arms is a
    # sequence-length / resolution proxy: the head sees each clip's valid-slot count through
    # key_padding_mask and IMAGE-token count is strongly family-correlated (64 vs 1024).
    s_len = dec.get("surplus_len_adjusted", float("nan"))
    if surplus >= COS_EPS and np.isfinite(s_len) and s_len < COS_EPS:
        stamps.append("LENGTH_PROXY_SUSPECT")
    if "ARM_A5_MISSING" in dec.get("arm_flags", []):
        stamps.append("ARM_A5_MISSING_ORACLE_WEAKENED")
    if gates.get("synth_mean_saturated"):
        stamps.append("SYNTH_MEAN_CONTROL_SATURATED")

    headline = (
        f"{verdict}: per-token hidden-state readout {'adds' if surplus >= COS_EPS else 'adds no'} "
        f"{surplus:+.4f} cosine over the VLM's own text (A_STACK={dec['A_STACK_cos']:.3f}, "
        f"AB={dec['AB_cos']:.3f}, base={dec['base_cos']:.3f}); CI95="
        f"[{ci_low:+.4f}, {ci_high:+.4f}], p_signflip={inf['p_signflip']:.3f}; "
        f"pooling gain L2-L0={pg:+.4f} -> {pool}."
    )
    licensed = {
        "SURPLUS_CONFIRMED": (
            f"hidden states add >= {COS_EPS} cosine over the VLM's own text on "
            "delta_dino under this readout at N=500, and the sign holds across families"
        ),
        "SURPLUS_FAMILY_LOCAL": (
            f"hidden states add >= {COS_EPS} cosine over text WITHIN families seen in "
            "training only; not demonstrated across held-out families"
        ),
        "NO_SURPLUS": (
            f"no surplus >= {COS_EPS} cosine on delta_dino/delta_siglip under this readout at N=500"
        ),
    }.get(
        verdict,
        "no claim licensed: the instrument or the optimization, not the hypothesis, is what failed",
    )
    dec.update(
        {
            "verdict": verdict,
            "verdict_conjuncts": conj,
            "pooling_verdict": pool,
            "localization": localization,
            "relationship": rel,
            "extra_stamps": stamps,
            "headline": headline,
            "licensed_claim": licensed,
        }
    )
    return dec


def write_report(path: Path, res: dict) -> None:
    """Write REPORT.md: primary verdict first, everything else labelled exploratory.

    Args:
        path: Output path.
        res: The results dict about to be serialized.
    """
    d, g, n, i = res["decision"], res["gates"], res["nulls"], res["inference"]
    lines = [
        "# SURPLUS TEST — report",
        "",
        f"## VERDICT: {d['verdict']}",
        "",
        d["headline"],
        "",
        f"**LICENSED CLAIM:** {d['licensed_claim']}",
        "",
        f"- primary cell: `{d['primary_cell_id']}`",
        f"- base={d['base_cos']:.4f}  A_STACK={d['A_STACK_cos']:.4f}  "
        f"A_ORACLE={d['A_ORACLE_cos']:.4f} ({d['A_ORACLE_source']})  "
        f"A_TRAINSEL={d['A_TRAINSEL_cos']:.4f}  B={d['B_cos']:.4f}  AB={d['AB_cos']:.4f}",
        f"- surplus={d['surplus']:+.4f} (vs oracle {d['surplus_vs_oracle']:+.4f}, "
        f"len-adjusted {d.get('surplus_len_adjusted', float('nan')):+.4f}, "
        f"cross-family {d.get('surplus_cross_family', float('nan')):+.4f}), "
        f"b_over_base={d['b_over_base']:+.4f}, converse={d['converse']:+.4f}",
        f"- CI95=[{i['ci95'][0]:+.4f}, {i['ci95'][1]:+.4f}]  p_signflip={i['p_signflip']:.4f}  "
        f"sd={i['d_sd']:.3f} ICC={i['icc_family']:.2f} ESS={i['ess']:.0f} MDE80={i['mde_80']:.4f}",
        f"- shuffle nulls: within-family p95={n['within_family']['surplus_p95']:+.4f} "
        f"(n={n['within_family']['n_draws']}), global p95={n['global']['surplus_p95']:+.4f}",
        f"- pooling verdict: **{d['pooling_verdict']}** "
        f"(L2-L0={d['pooling_gain_L2_minus_L0']:+.4f})",
        f"- relationship: {d['relationship']}  localization: {d['localization']}",
        f"- stamps: {', '.join(d['extra_stamps']) or 'none'}",
        "",
        "## Conjuncts",
        "",
        "| conjunct | value |",
        "| --- | --- |",
    ]
    for k, v in d["verdict_conjuncts"].items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "## Pooling ladder (base residual, B_all)",
        "",
        "| rung | S | cos |",
        "| --- | --- | --- |",
    ]
    for row in res["rows"]:
        if (
            row["ridge_features"] == "base"
            and row["head_memory"] == "B_all"
            and row["row_set"] == PRIMARY_ROWSET
            and row["cv"] == PRIMARY_CV
            and row["target"] == PRIMARY_TARGET
        ):
            lines.append(f"| {row['rung']} | {row['S_max']} | {row['cos']:.4f} |")
    lines += ["", "## Gates", "", "```", json.dumps(g, indent=2), "```", ""]
    lines += [
        "## All cells — *exploratory: cannot change the verdict*",
        "",
        "| cell | role | cos | train_cos | dbase | dA | n_params | flags |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in res["rows"]:
        lines.append(
            f"| `{row['cell_id']}` | {row['role']} | {row['cos']:.4f} | {row['train_cos']:.4f} | "
            f"{row['delta_vs_base']:+.4f} | {row['delta_vs_A_STACK']:+.4f} | {row['n_params']} | "
            f"{','.join(row['flags']) or '-'} |"
        )
    path.write_text("\n".join(lines) + "\n")


def print_summary(res: dict) -> None:
    """Print the exact stdout summary shape from the spec.

    Args:
        res: The results dict.
    """
    d, g, n, i = res["decision"], res["gates"], res["nulls"], res["inference"]
    m = res["meta"]
    lad = d["ladder"]
    print("\n=== SURPLUS TEST: PRIMARY ===", flush=True)
    print(
        f"cell   {d['primary_cell_id']}   n={m['n_clips']} fam={m['n_families']} "
        f"F={m['F_primary']} S<={m['token_cap']} params={m['n_params_head']}",
        flush=True,
    )
    print(
        f"base={d['base_cos']:.3f}  A_STACK={d['A_STACK_cos']:.3f}  "
        f"A_ORACLE={d['A_ORACLE_cos']:.3f} ({d['A_ORACLE_source']})  "
        f"B={d['B_cos']:.3f}  AB={d['AB_cos']:.3f}",
        flush=True,
    )
    print(
        f"surplus(AB-A_STACK) = {d['surplus']:+.4f}   vs A_ORACLE = "
        f"{d['surplus_vs_oracle']:+.4f}   frac_headroom = {100 * d['frac_headroom']:.1f}%",
        flush=True,
    )
    print(
        f"CI95 = [{i['ci95'][0]:+.4f}, {i['ci95'][1]:+.4f}]  p_signflip = {i['p_signflip']:.3f}  "
        f"shuffle_p95 = {n['within_family']['surplus_p95']:+.4f}  "
        f"({n['within_family']['n_draws']} within-family draws)",
        flush=True,
    )
    print(
        f"sd(d)={i['d_sd']:.3f} ICC={i['icc_family']:.2f} ESS={i['ess']:.0f} "
        f"SE={i['se']:.4f} MDE80={i['mde_80']:.4f}",
        flush=True,
    )
    print(
        f"b_over_base = {d['b_over_base']:+.4f} (beats_base = {d['beats_base']})      "
        f"converse(text|hidden) = {d['converse']:+.4f}",
        flush=True,
    )
    print("=== POOLING LADDER (base residual, B_all) ===", flush=True)
    print(
        f"  L0(S=1)={lad.get('L0', float('nan')):.3f}  L1(S=64)={lad.get('L1', float('nan')):.3f}  "
        f"L2(S=T)={lad.get('L2', float('nan')):.3f}  L2p={lad.get('L2p', float('nan')):.3f}   "
        f"L2-L0={d['pooling_gain_L2_minus_L0']:+.4f}  -> {d['pooling_verdict']}",
        flush=True,
    )
    print(
        f"=== LOCALIZATION ===  B_all={d['surplus']:+.4f}  "
        f"B_img={d.get('surplus_B_img', float('nan')):+.4f}  "
        f"B_gen={d.get('surplus_B_gen', float('nan')):+.4f}",
        flush=True,
    )
    lc = g["learning_curve"]
    print(
        f"=== GATES ===  synth_mean L0/L2={g['synth_mean_L0']:.2f}/{g['synth_mean_L2']:.2f} "
        f"{'PASS' if g['synth_mean_pass'] else 'FAIL'} | quartile "
        f"{g['synth_quartile_gain']:+.2f} {'PASS' if g['synth_quartile_pass'] else 'FAIL'} | max "
        f"{g['synth_max_gain']:+.2f} {'PASS' if g['synth_max_pass'] else 'FAIL'}",
        flush=True,
    )
    dom = "PASS" if (g["dominance_nested"] and g["dominance_L2p_ge_L0"]) else "FAIL"
    print(
        f"               dominance {dom} "
        f"| fit={g['fit_adequacy']} | curve 125/250/500="
        f"{lc['125']:.2f}/{lc['250']:.2f}/{lc['500']:.2f} flat={lc['flat_by_250']}",
        flush=True,
    )
    print(
        f"               MDE_ok={g['mde_ok']} | B fit-adequate={g['b_fit_adequate']} "
        f"(train_B={g['train_cos_B']:.3f} vs A-head {g['train_cos_A_head_max']:.3f}) | "
        f"ceiling(n={g['ceiling_n']}) {g['ceiling_L2_minus_base']:+.4f} | "
        f"B->A_text {g['b_to_atext_cos']:.3f} [diagnostic]",
        flush=True,
    )
    print(
        f"               len-adjusted surplus = {d.get('surplus_len_adjusted', float('nan')):+.4f}"
        f"   seed-matched surplus = {d.get('surplus_seed_matched', float('nan')):+.4f}",
        flush=True,
    )
    print(f"=== VERDICT: {d['verdict']} ===", flush=True)
    print(d["headline"], flush=True)
    print(f"LICENSED CLAIM: {d['licensed_claim']}", flush=True)


# --------------------------------------------------------------------------- #
# Alignment + pre-registration
# --------------------------------------------------------------------------- #
def align_rows(out_dir: Path, gt_base: str, cache_root: str) -> dict:
    """Discover clips and align them to the cached targets / baselines / generations.

    Args:
        out_dir: Dir holding ``targets.npz`` / ``baseline_inputs.npz`` /
            ``solve_rate_generations.json``.
        gt_base: VBVR-Bench GT tree.
        cache_root: Reasoning-cache tree.

    Returns:
        Dict with ``clips``, ``clip_ids``, ``targets``, ``base_blocks``, ``gen_json``.
    """
    tz = np.load(out_dir / "targets.npz", allow_pickle=True)
    bz = np.load(out_dir / "baseline_inputs.npz", allow_pickle=True)
    t_ids = [str(x) for x in tz["clip_ids"]]
    if [str(x) for x in bz["clip_ids"]] != t_ids:
        raise SystemExit("[surplus] targets.npz / baseline_inputs.npz clip order mismatch")
    pos = {c: i for i, c in enumerate(t_ids)}

    clips = [
        c
        for c in data_io.list_clips(gt_base, cache_root, require_cache=True, require_gt=True)
        if c.clip_id in pos
    ]
    if not clips:
        raise SystemExit(f"[surplus] no clips under {cache_root} intersect targets in {out_dir}")
    rows = np.array([pos[c.clip_id] for c in clips])

    gen_path = out_dir / "solve_rate_generations.json"
    gen_json: dict[str, dict] = {}
    if gen_path.is_file():
        gen_json = {str(r["clip_id"]): r for r in json.loads(gen_path.read_text())}
        missing = [c.clip_id for c in clips if c.clip_id not in gen_json]
        if missing:
            raise SystemExit(
                f"[surplus] solve_rate_generations.json misses {len(missing)} clips "
                f"(e.g. {missing[:3]}); arm A6 would be silently blank"
            )
    else:
        raise SystemExit(f"[surplus] missing {gen_path} (arm A6 source)")

    first_dino = np.asarray(bz["first_dino_cls"])[rows].astype(np.float32)
    first_sig = np.asarray(bz["first_siglip"])[rows].astype(np.float32)
    prompt_sig = np.asarray(bz["prompt_siglip"])[rows].astype(np.float32)
    final_dino = np.asarray(tz["final_dino_cls"])[rows].astype(np.float32)
    final_sig = np.asarray(tz["final_siglip"])[rows].astype(np.float32)
    return {
        "clips": clips,
        "clip_ids": [c.clip_id for c in clips],
        "targets": {
            "delta_dino": (final_dino - first_dino).astype(np.float32),
            "delta_siglip": (final_sig - first_sig).astype(np.float32),
            "abs_dino": final_dino,
        },
        "base_blocks": {
            "first_dino_cls": first_dino,
            "first_siglip": first_sig,
            "prompt_siglip": prompt_sig,
        },
        "gen_json": gen_json,
    }


def write_prereg(out_dir: Path, folds: list, meta: dict) -> tuple[dict, str]:
    """Write PREREG.json (with its own sha256) BEFORE any fitting happens.

    Args:
        out_dir: Output dir.
        folds: The exact primary fold index arrays.
        meta: Build/config metadata to freeze.

    Returns:
        ``(prereg_dict, sha256_hex)``.
    """
    primary = (
        f"base+A_STACK|{PRIMARY_VIEW}/{PRIMARY_RUNG}@{PRIMARY_TARGET}@{PRIMARY_ROWSET}@{PRIMARY_CV}"
    )
    secondary = [
        f"base+A_STACK|{v}/{PRIMARY_RUNG}@{PRIMARY_TARGET}@{PRIMARY_ROWSET}@{PRIMARY_CV}"
        for v in VIEWS
    ] + [
        f"base+A_STACK|{PRIMARY_VIEW}/{PRIMARY_RUNG}@{PRIMARY_TARGET}@{PRIMARY_ROWSET}@cross_family",
        f"base+A_STACK|{PRIMARY_VIEW}/{PRIMARY_RUNG}@{PRIMARY_TARGET}@ID250@{PRIMARY_CV}",
        f"base+A_STACK|{PRIMARY_VIEW}/{PRIMARY_RUNG}@{PRIMARY_TARGET}@OOD250@{PRIMARY_CV}",
        f"base+A_STACK|{PRIMARY_VIEW}/{PRIMARY_RUNG}@delta_siglip@{PRIMARY_ROWSET}@{PRIMARY_CV}",
        f"base+A_STACK|{PRIMARY_VIEW}/{PRIMARY_RUNG}@abs_dino@{PRIMARY_ROWSET}@{PRIMARY_CV}",
    ]
    prereg = {
        "primary_cell_id": primary,
        "secondary_cell_ids": secondary,
        "thresholds": {
            "cos_eps": COS_EPS,
            "ci_low_gt": 0.0,
            "p_signflip_lt": 0.05,
            "pooling_gain_eps": COS_EPS,
            "synth_mean_min": 0.90,
            "synth_gain_min": 0.20,
            "dominance_slack": COS_EPS,
            "learning_curve_flat": 0.01,
            "mde_max": COS_EPS,
        },
        "rp": {"dim": RP_DIM, "seed": RP_SEED, "taps": list(PRIMARY_TAPS)},
        "seeds": list(SEEDS),
        "nulls": {"within_family": N_NULL_WITHIN, "global": N_NULL_GLOBAL},
        "folds": [[tr.tolist(), te.tolist()] for tr, te in folds],
        "build": meta,
    }
    blob = json.dumps(prereg, indent=2, sort_keys=True)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    (out_dir / "PREREG.json").write_text(blob)
    print(f"[surplus] wrote PREREG.json sha256={sha[:16]}...", flush=True)
    return prereg, sha


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:  # noqa: C901 - single-file throwaway driver
    """Run the whole surplus test and write the JSON artifact + REPORT.md."""
    global RP_DIM, RP_SEED
    ap = argparse.ArgumentParser(description="the surplus test (throwaway research code)")
    ap.add_argument("--out-dir", default=data_io.DEFAULT_OUT_DIR)
    ap.add_argument(
        "--results-dir", default="", help="where artifacts go (default <out-dir>/../surplus_test)"
    )
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", default=data_io.DEFAULT_CACHE_ROOT)
    ap.add_argument(
        "--ceiling-cache-root", default="/outputs/vbvr-bench/vlm_cache/qwen3vl8b-diffceil"
    )
    ap.add_argument("--label", default="planning")
    ap.add_argument("--workers", type=int, default=20, help="Phase-0 parallel cache readers")
    ap.add_argument("--token-cap", type=int, default=T_MAX)
    ap.add_argument("--rp-dim", type=int, default=RP_DIM)
    ap.add_argument("--rp-seed", type=int, default=RP_SEED)
    ap.add_argument("--taps", default=",".join(str(t) for t in PRIMARY_TAPS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--n-null-within", type=int, default=N_NULL_WITHIN)
    ap.add_argument("--n-null-global", type=int, default=N_NULL_GLOBAL)
    ap.add_argument("--time-budget-min", type=float, default=100.0)
    ap.add_argument("--force-build", action="store_true", help="rebuild the token memmaps")
    ap.add_argument("--enable-bge", action="store_true", help="attempt the optional A7 arm")
    ap.add_argument("--skip-ceiling", action="store_true")
    ap.add_argument(
        "--fold-len-into-base",
        action="store_true",
        help="add the 3 log-count features to `base` (default: separate control cell)",
    )
    args = ap.parse_args()

    RP_DIM, RP_SEED = int(args.rp_dim), int(args.rp_seed)
    taps = tuple(int(x) for x in args.taps.split(",") if x != "")
    seeds = tuple(int(x) for x in args.seeds.split(",") if x != "")
    t_start = time.time()
    torch = _torch()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    res_dir = Path(args.results_dir) if args.results_dir else out_dir.parent / "surplus_test"
    res_dir.mkdir(parents=True, exist_ok=True)
    print(f"[surplus] device={device} out={out_dir} results={res_dir}", flush=True)

    def budget_left(name: str) -> bool:
        """True if `name` (an OPTIONAL block) still fits in the time budget.

        The per-block cap rises with the block's rank in ``OPTIONAL_ORDER``, so blocks
        are dropped in exactly the pre-registered order (all-8 view first, learning
        curve last). The primary cell, its gates, its nulls and the ladder are never
        routed through here and so are never skippable.
        """
        rank = OPTIONAL_ORDER.index(name) if name in OPTIONAL_ORDER else len(OPTIONAL_ORDER)
        cap = args.time_budget_min * (0.55 + 0.04 * rank)
        el = (time.time() - t_start) / 60.0
        ok = el < cap
        if not ok:
            print(
                f"[surplus] SKIP optional block {name} ({el:.0f} min elapsed, cap {cap:.0f})",
                flush=True,
            )
        return ok

    # ---- alignment ------------------------------------------------------- #
    al = align_rows(out_dir, args.gt_base, args.cache_root)
    clips, clip_ids = al["clips"], al["clip_ids"]
    n = len(clips)
    families = np.array(["/".join(c.split("/")[:2]) for c in clip_ids])
    idxs = np.array([c.split("/")[-1] for c in clip_ids])
    splits = np.array([c.split("/")[0] for c in clip_ids])
    rows_all = np.arange(n)
    folds_primary = run_all._within_family_folds(families, idxs)
    print(f"[surplus] N={n} clips, {len(np.unique(families))} families", flush=True)

    # ---- Phase 0 --------------------------------------------------------- #
    tm = build_token_memory(
        clips, res_dir, args.cache_root, args.label, args.workers, args.token_cap, args.force_build
    )
    prereg, prereg_sha = write_prereg(res_dir, folds_primary, tm.meta)

    # ---- Phase 1 --------------------------------------------------------- #
    arms = build_text_arms(
        tm, clip_ids, al["gen_json"], res_dir, device, args.enable_bge, args.force_build
    )
    feats: dict[str, np.ndarray] = dict(arms["feats"])
    bb = al["base_blocks"]
    base_core = np.hstack([bb["first_dino_cls"], bb["first_siglip"], bb["prompt_siglip"]])
    counts = np.log1p(
        np.stack(
            [
                tm.n_tokens.astype(np.float32),
                tm.region_counts[:, data_io.REGION_IMAGE].astype(np.float32),
                tm.region_counts[:, data_io.REGION_INSTRUCTION].astype(np.float32),
                np.minimum(tm.num_answer, 768).astype(np.float32),
            ],
            axis=1,
        )
    )
    feats["base"] = np.hstack([base_core, counts]) if args.fold_len_into_base else base_core
    feats["lenonly"] = counts

    a_blocks = tuple(k for k in ("A1", "A2", "A5", "A6", "A7") if k in feats)
    spec_base = RidgeSpec("base", ("base",))
    spec_baselen = RidgeSpec("base+len", ("base", "lenonly"))
    spec_a = RidgeSpec("base+A_STACK", ("base",) + a_blocks, tfidf=True)
    spec_alen = RidgeSpec("base+len+A_STACK", ("base", "lenonly") + a_blocks, tfidf=True)
    spec_mean = RidgeSpec("mean")
    spec_a6 = RidgeSpec("base+A6", ("base", "A6"))
    # A6 is already covered by spec_a6 -> excluding it here keeps every cell_id unique.
    single_a = {k: RidgeSpec(f"base+{k}", ("base", k)) for k in a_blocks if k != "A6"}
    single_a["A3"] = RidgeSpec("base+A3", ("base",), tfidf=True)

    ctx = CellCtx(
        feats=feats,
        texts=arms["texts_full"],
        families=families,
        idxs=idxs,
        device=device,
        seeds=seeds,
        max_epochs=args.max_epochs,
        patience=args.patience,
    )
    tgts = al["targets"]

    # ---- memory views ---------------------------------------------------- #
    cols = tap_columns(taps, RP_DIM)
    views: dict[tuple[str, str], MemView] = {}
    for v in VIEWS:
        for rung in RUNGS:
            views[(v, rung)] = build_memview(tm.base, tm.masks[v], tm.n_tokens, cols, rung, v)
        print(
            f"[surplus] view {v}: S(L2)={views[(v, 'L2')].s_max} F={views[(v, 'L2')].f_dim}",
            flush=True,
        )
    _, np_ref = _make_head(768, 1024, 8, torch.device("cpu"))
    if np_ref != N_PARAMS_REF:
        raise SystemExit(f"[surplus] head n_params={np_ref} != pre-registered {N_PARAMS_REF}")
    n_params_by_rung = {r: views[(PRIMARY_VIEW, r)].f_dim for r in RUNGS}
    if len(set(n_params_by_rung.values())) != 1:
        raise SystemExit("[surplus] ladder rungs differ in F -> parameter parity broken")

    rows: list[dict] = []
    cos_by_cell: dict[str, np.ndarray] = {}

    def run(
        cell_id,
        role,
        spec,
        mem,
        y_name,
        row_set="all500",
        rowsel=None,
        cv=PRIMARY_CV,
        split="all",
        y_override=None,
    ):
        """Evaluate + record one cell."""
        rs = rows_all if rowsel is None else rowsel
        fam, ix = families[rs], idxs[rs]
        fl = (
            run_all._within_family_folds(fam, ix)
            if cv == "within_family"
            else run_all._group_kfold_folds(fam, 5)
        )
        y_full = tgts[y_name] if y_override is None else y_override
        rec = eval_cell(
            ctx,
            cell_id=cell_id,
            role=role,
            spec=spec,
            mem=mem,
            y_full=y_full,
            y_name=y_name,
            rows=rs,
            folds=fl,
            cv=cv,
            row_set=row_set,
            split=split,
        )
        cos_by_cell[cell_id] = rec.pop("_cos_rows")
        rows.append(rec)
        print(
            f"[surplus] {cell_id:70s} cos={rec['cos']:.4f} train={rec['train_cos']:.4f} "
            f"({(time.time() - t_start) / 60:.0f}m)",
            flush=True,
        )
        return rec

    # ---- ridge / baseline cells ------------------------------------------ #
    run("mean@delta_dino@all500@within_family", "control", spec_mean, None, PRIMARY_TARGET)
    r_base = run("base@delta_dino@all500@within_family", "primary", spec_base, None, PRIMARY_TARGET)
    run("base+len@delta_dino@all500@within_family", "control", spec_baselen, None, PRIMARY_TARGET)
    r_a = run(
        "base+A_STACK@delta_dino@all500@within_family", "primary", spec_a, None, PRIMARY_TARGET
    )
    r_a6 = run(
        "base+A6@delta_dino@all500@within_family", "secondary", spec_a6, None, PRIMARY_TARGET
    )
    oracle_cells = {"A_STACK": r_a["cos"], "A6": r_a6["cos"]}
    for k, sp in single_a.items():
        oracle_cells[k] = run(
            f"base+{k}@delta_dino@all500@within_family", "secondary", sp, None, PRIMARY_TARGET
        )["cos"]

    # ---- arm-A NONLINEAR readouts (spec §4: A_ORACLE is over ridge AND _mlp_probe) --- #
    # Without these, arm A's side of `surplus` is a LINEAR map while arm B gets a
    # 2M-parameter attention head, so plain nonlinearity would be scored as surplus.
    # Never budget-gated: A_ORACLE feeds verdict conjunct (b').
    def run_mlp(cell_id: str, spec: RidgeSpec) -> float:
        """Evaluate + record an MLP readout cell and return its cosine."""
        rec_m = mlp_cell(
            ctx,
            cell_id=cell_id,
            role="secondary",
            spec=spec,
            y_full=tgts[PRIMARY_TARGET],
            y_name=PRIMARY_TARGET,
            rows=rows_all,
            folds=folds_primary,
            cv=PRIMARY_CV,
            row_set="all500",
        )
        cos_by_cell[cell_id] = rec_m.pop("_cos_rows")
        rows.append(rec_m)
        print(f"[surplus] {cell_id:70s} cos={rec_m['cos']:.4f} (mlp)", flush=True)
        return float(rec_m["cos"])

    for k, sp in list(single_a.items()) + [("A_STACK", spec_a), ("A6", spec_a6)]:
        oracle_cells[f"{k}/mlp"] = run_mlp(
            f"{sp.name}#mlp@delta_dino@all500@within_family",
            sp,
        )

    # ---- arm-A head parity cells (same head class, same F, same n_params) --- #
    # Also never budget-gated (A_ORACLE / conjunct b', and the fit-adequacy comparator).
    def _mean_rung(mv: MemView) -> MemView:
        """L0 (S=1) version of an arm-A memory: mean over its valid slots."""
        pooled = np.stack(
            [
                np.asarray(mv.arr[i, : max(int(mv.lengths[i]), 1)], np.float32).mean(0)
                for i in range(mv.arr.shape[0])
            ]
        )
        return MemView(
            mv.name,
            "L0",
            pooled[:, None, :].astype(np.float16),
            np.ones(mv.arr.shape[0], dtype=np.int32),
            mv.f_dim,
        )

    a_head_train: list[float] = []
    for mname, mv in arms["mems"].items():
        for rung in ("L0", "L2"):
            mm = mv if rung == "L2" else _mean_rung(mv)
            rec = run(
                f"base|{mname}/{rung}@delta_dino@all500@within_family",
                "secondary",
                spec_base,
                mm,
                PRIMARY_TARGET,
            )
            oracle_cells[f"{mname}/{rung}"] = rec["cos"]
            if rung == "L2":
                a_head_train.append(float(rec["train_cos"]))

    # A_STACK through the SAME nonlinear head (S=1), so the headline comparator itself
    # has a nonlinear readout available and cannot be beaten on readout class alone.
    if a_blocks:
        a_stack_vec = np.hstack([feats[k] for k in a_blocks]).astype(np.float32)
        _asm = project_memory(
            a_stack_vec[:, None, :].astype(np.float16),
            np.ones(n, dtype=np.int32),
            "A_STACKMEM",
            768,
            seed=93,
        )
        a_stack_mem = MemView("A_STACKMEM", "L0", _asm.arr, _asm.lengths, _asm.f_dim)
        rec = run(
            "base|A_STACKMEM/L0@delta_dino@all500@within_family",
            "secondary",
            spec_base,
            a_stack_mem,
            PRIMARY_TARGET,
        )
        oracle_cells["A_STACKMEM/L0"] = rec["cos"]
        a_head_train.append(float(rec["train_cos"]))

    a_oracle_src = max(oracle_cells, key=lambda k: oracle_cells[k])
    a_oracle = float(oracle_cells[a_oracle_src])

    # ---- the pooling ladder (THE experiment) ----------------------------- #
    ladder: dict[str, float] = {}
    surplus_by_view: dict[str, float] = {}
    b_by_view: dict[str, float] = {}
    for v in VIEWS:
        for rung in RUNGS:
            for sp in (spec_base, spec_a):
                is_primary = v == PRIMARY_VIEW and rung == PRIMARY_RUNG and sp is spec_a
                role = "primary" if is_primary else "secondary"
                cid = f"{sp.name}|{v}/{rung}@delta_dino@all500@within_family"
                rec = run(cid, role, sp, views[(v, rung)], PRIMARY_TARGET)
                if v == PRIMARY_VIEW and sp is spec_base:
                    ladder[rung] = rec["cos"]
                if rung == PRIMARY_RUNG and sp is spec_a:
                    surplus_by_view[v] = rec["cos"] - r_a["cos"]
                if rung == PRIMARY_RUNG and sp is spec_base:
                    b_by_view[v] = rec["cos"]

    primary_id = f"base+A_STACK|{PRIMARY_VIEW}/{PRIMARY_RUNG}@delta_dino@all500@within_family"
    r_ab = next(r for r in rows if r["cell_id"] == primary_id)
    r_b = next(
        r
        for r in rows
        if r["cell_id"] == f"base|{PRIMARY_VIEW}/{PRIMARY_RUNG}@delta_dino@all500@within_family"
    )
    ab_cos = r_ab["cos"]
    b_cos = b_by_view[PRIMARY_VIEW]
    surplus = ab_cos - r_a["cos"]
    # SEED-MATCHED statistics for the shuffle comparison: the observed head cosine is a
    # 3-seed ensemble (variance reduction that the 1-seed null draws do NOT get), so the
    # ensemble number would beat its own null by roughly the ensembling gain (~0.01-0.03,
    # the same order as COS_EPS). The headline stays the ensemble; conjunct (c) uses these.
    surplus_sm = float(np.mean(r_ab["cos_per_seed"] or [ab_cos])) - r_a["cos"]
    b_over_base_sm = float(np.mean(r_b["cos_per_seed"] or [b_cos])) - r_base["cos"]

    # ---- cross-family confirmation (verdict conjunct d — NEVER budget-gated) --------- #
    surplus_cross = float("nan")
    for rung in ("L0", "L2"):
        for sp in (spec_base, spec_a):
            cid = f"{sp.name}|{PRIMARY_VIEW}/{rung}@delta_dino@all500@cross_family"
            rec = run(
                cid,
                "secondary",
                sp,
                views[(PRIMARY_VIEW, rung)],
                PRIMARY_TARGET,
                cv="cross_family",
            )
            if rung == "L2" and sp is spec_a:
                a_cross = run(
                    "base+A_STACK@delta_dino@all500@cross_family",
                    "secondary",
                    spec_a,
                    None,
                    PRIMARY_TARGET,
                    cv="cross_family",
                )
                surplus_cross = rec["cos"] - a_cross["cos"]

    # ---- synthetic per-token positive controls (BLOCKING gate 1) ---------- #
    # Run BEFORE any optional block: a failed synthetic control voids the verdict, so it
    # must never be the thing that gets starved by the time budget.
    prim_mem = views[(PRIMARY_VIEW, "L2")]
    rng = np.random.default_rng(1234)
    u = rng.standard_normal(prim_mem.f_dim).astype(np.float32)
    u /= np.linalg.norm(u)
    w_mat = (rng.standard_normal((prim_mem.f_dim, 64)) / np.sqrt(prim_mem.f_dim)).astype(np.float32)
    y_syn = {k: np.zeros((n, 64), dtype=np.float32) for k in ("mean", "quart", "max")}
    for i in range(n):
        k = int(prim_mem.lengths[i])
        blk = np.asarray(prim_mem.arr[i, :k], dtype=np.float32)
        s = blk @ u
        q = max(int(round(0.25 * k)), 1)
        order = np.argsort(s)
        mu_blk = blk.mean(0)
        y_syn["mean"][i] = mu_blk @ w_mat
        # `quart` and `max` are DEVIATIONS from the clip mean on purpose. The raw RP'd
        # states carry a huge corpus-wide massive-activation component M plus a clip offset
        # d_i, and `_cos_rows` is an UNCENTERED per-row cosine — so an absolute top-token
        # target would be ~(M + d_i)W, which L0 reproduces exactly, pinning
        # cos(L2) - cos(L0) near 0 and making the +0.20 gate unpassable by construction
        # (INSTRUMENT_UNDERPOWERED for every outcome). Subtracting the clip mean cancels
        # M and d_i, so mean-pooling provably cannot represent the target.
        y_syn["quart"][i] = (blk[order[-q:]].mean(0) - blk[order[:q]].mean(0)) @ w_mat
        y_syn["max"][i] = (blk[int(np.argmax(s))] - mu_blk) @ w_mat
    syn_cos: dict[tuple[str, str], float] = {}
    for k, yv in y_syn.items():
        for rung in RUNGS:
            rec = eval_cell(
                ctx,
                cell_id=f"synth_{k}|{PRIMARY_VIEW}/{rung}",
                role="synthetic",
                spec=None,
                mem=views[(PRIMARY_VIEW, rung)],
                y_full=yv,
                y_name=f"synth_{k}",
                rows=rows_all,
                folds=folds_primary,
                cv=PRIMARY_CV,
                row_set="all500",
            )
            rec.pop("_cos_rows")
            rows.append(rec)
            syn_cos[(k, rung)] = rec["cos"]
            print(f"[surplus] synth_{k}/{rung} cos={rec['cos']:.4f}", flush=True)

    # ---- label-shuffle nulls (per rung -> capacity-corrected) ------------- #
    # Pre-registered as NON-SKIPPABLE (conjunct c is the only correction for the head's 2M
    # free parameters), so they run here — right after the ladder and the blocking gate —
    # not after every diagnostic. `decide()` refuses conjunct (c) below MIN_NULL_DRAWS.
    def null_draw(seed: int, mode: str) -> tuple[float, float]:
        """One shuffled-label refit of the FULL primary pipeline (1 seed)."""
        r = np.random.default_rng(seed)
        y = tgts[PRIMARY_TARGET]
        y_s = (
            within_family_shuffle(y, families, r)
            if mode == "within_family"
            else y[r.permutation(n)]
        )
        nctx = CellCtx(
            feats=feats,
            texts=arms["texts_full"],
            families=families,
            idxs=idxs,
            device=device,
            seeds=(seeds[0],),
            max_epochs=args.max_epochs,
            patience=args.patience,
        )
        kw = dict(
            y_full=y_s,
            y_name=f"null{seed}",
            rows=rows_all,
            folds=folds_primary,
            cv=PRIMARY_CV,
            row_set="all500",
        )
        a_n = eval_cell(nctx, cell_id=f"null_a_{seed}", role="null", spec=spec_a, mem=None, **kw)
        ab_n = eval_cell(
            nctx, cell_id=f"null_ab_{seed}", role="null", spec=spec_a, mem=prim_mem, **kw
        )
        base_n = eval_cell(
            nctx, cell_id=f"null_base_{seed}", role="null", spec=spec_base, mem=None, **kw
        )
        b_n = eval_cell(
            nctx, cell_id=f"null_b_{seed}", role="null", spec=spec_base, mem=prim_mem, **kw
        )
        return ab_n["cos"] - a_n["cos"], b_n["cos"] - base_n["cos"]

    nulls: dict[str, dict] = {}
    # Hard wall only; the nulls are funded first so this should not bind.
    null_deadline = args.time_budget_min * 1.2
    for mode, count, base_seed in (
        ("within_family", args.n_null_within, 9000),
        ("global", args.n_null_global, 9500),
    ):
        draws = []
        for k in range(count):
            if (time.time() - t_start) / 60.0 > null_deadline:
                print(f"[surplus] null budget exhausted after {k} {mode} draws", flush=True)
                break
            draws.append(null_draw(base_seed + k, mode))
        s_d = [d[0] for d in draws]
        b_d = [d[1] for d in draws]
        nulls[mode] = {
            # NaN (never 0.0) when the draws are missing: a fabricated null of {0.0} would
            # silently turn conjunct (c) into "surplus is positive".
            "n_draws": len(draws),
            "surplus_p95": float(np.percentile(s_d, 95)) if s_d else float("nan"),
            "surplus_max": float(np.max(s_d)) if s_d else float("nan"),
            "b_over_base_p95": float(np.percentile(b_d, 95)) if b_d else float("nan"),
            "draws": [[float(a), float(b)] for a, b in draws],
        }
        print(
            f"[surplus] nulls[{mode}] n={len(draws)} surplus_p95={nulls[mode]['surplus_p95']:+.4f}",
            flush=True,
        )
    if nulls["within_family"]["n_draws"] < MIN_NULL_DRAWS:
        print(
            f"[surplus] WARNING: only {nulls['within_family']['n_draws']} within-family null "
            f"draws (< {MIN_NULL_DRAWS}) -> conjunct (c) UNAVAILABLE, verdict cannot be "
            "SURPLUS_CONFIRMED",
            flush=True,
        )

    # ---- length/geometry-proxy control WITH A HEAD (spec §8) ----------------- #
    # `base+len` as a ridge-only row cannot rule the proxy out: at L2 the head reads each
    # clip's valid-slot count straight off `key_padding_mask`, and IMAGE-token count is
    # strongly family-correlated (64 for small frames vs 1024 for the 1024^2 families).
    # The decisive comparison is base+len+A_STACK|B/L2 vs base+len+A_STACK. Reported as
    # `surplus_len_adjusted` and stamped LENGTH_PROXY_SUSPECT if the surplus evaporates;
    # `base` itself stays 2560-d so the PRE-REGISTERED primary cell is untouched.
    surplus_len_adj = float("nan")
    if budget_left("len_proxy"):
        r_alen = run(
            "base+len+A_STACK@delta_dino@all500@within_family",
            "control",
            spec_alen,
            None,
            PRIMARY_TARGET,
        )
        r_alen_b = run(
            "base+len+A_STACK|B_all/L2@delta_dino@all500@within_family",
            "control",
            spec_alen,
            views[(PRIMARY_VIEW, "L2")],
            PRIMARY_TARGET,
        )
        surplus_len_adj = r_alen_b["cos"] - r_alen["cos"]
        run(
            "base+len|B_all/L2@delta_dino@all500@within_family",
            "control",
            spec_baselen,
            views[(PRIMARY_VIEW, "L2")],
            PRIMARY_TARGET,
        )

    # ---- per-split secondary configs (optional) --------------------------- #
    with never_fatal("per_split"):
        if budget_left("per_split"):
            for ds, tag in (("In-Domain_50", "ID250"), ("Out-of-Domain_50", "OOD250")):
                sel = np.where(splits == ds)[0]
                for rung in ("L0", "L2"):
                    for sp in (spec_base, spec_a):
                        run(
                            f"{sp.name}|{PRIMARY_VIEW}/{rung}@delta_dino@{tag}@within_family",
                            "secondary",
                            sp,
                            views[(PRIMARY_VIEW, rung)],
                            PRIMARY_TARGET,
                            row_set=tag,
                            rowsel=sel,
                            split=ds,
                        )
                run(
                    f"base+A_STACK@delta_dino@{tag}@within_family",
                    "secondary",
                    spec_a,
                    None,
                    PRIMARY_TARGET,
                    row_set=tag,
                    rowsel=sel,
                    split=ds,
                )

    # ---- secondary targets ------------------------------------------------ #
    with never_fatal("secondary_targets"):
        if budget_left("secondary_targets"):
            for tname in ("delta_siglip", "abs_dino"):
                for sp in (spec_base, spec_a):
                    run(
                        f"{sp.name}|{PRIMARY_VIEW}/L2@{tname}@all500@within_family",
                        "secondary",
                        sp,
                        views[(PRIMARY_VIEW, "L2")],
                        tname,
                    )
                run(f"base@{tname}@all500@within_family", "secondary", spec_base, None, tname)
                run(f"base+A_STACK@{tname}@all500@within_family", "secondary", spec_a, None, tname)

    # ---- controls --------------------------------------------------------- #
    # (the length/geometry-proxy control is the base+len / base+len+A_STACK pair ABOVE,
    #  which is run WITH the head — a ridge-only base+len row cannot rule the proxy out.)
    with never_fatal("order_shuffle"):
        if budget_left("order_shuffle"):
            run(
                f"base|{PRIMARY_VIEW}_shuf/L2@delta_dino@all500@within_family",
                "control",
                spec_base,
                shuffle_tokens(views[(PRIMARY_VIEW, "L2")]),
                PRIMARY_TARGET,
            )
    with never_fatal("mid_tap_view"):
        mid = build_memview(
            tm.base,
            tm.masks[PRIMARY_VIEW],
            tm.n_tokens,
            tap_columns(MID_TAPS, RP_DIM),
            "L2",
            "B_all_mid",
        )
        run(
            "base|B_all_mid/L2@delta_dino@all500@within_family",
            "control",
            spec_base,
            mid,
            PRIMARY_TARGET,
        )
        del mid
    if budget_left("view_all8"):
        with never_fatal("view_all8"):
            all8 = build_memview(
                tm.base, tm.masks[PRIMARY_VIEW], tm.n_tokens, None, "L2", "B_all_tap8"
            )
            rec = run(
                "base|B_all_tap8/L2@delta_dino@all500@within_family",
                "control",
                spec_base,
                all8,
                PRIMARY_TARGET,
            )
            rec["flags"].append("DIFFERENT_N_PARAMS")
            del all8
    with never_fatal("norp"):
        if budget_left("norp") and tm.norp is not None:
            norp_view = MemView(
                "B_norp_l36",
                "L2",
                tm.norp,
                np.full(n, NORP_TAIL, dtype=np.int32),
                int(tm.norp.shape[2]),
            )
            rec = run(
                "base|B_norp_l36/L2@delta_dino@all500@within_family",
                "control",
                spec_base,
                norp_view,
                PRIMARY_TARGET,
            )
            rec["flags"].append("DIFFERENT_N_PARAMS")

    # ---- learning curve (gate 4) ------------------------------------------ #
    curve = {"500": b_cos, "125": float("nan"), "250": float("nan")}
    with never_fatal("learning_curve"):
        if budget_left("learning_curve"):
            fam_sorted = sorted(np.unique(families).tolist())
            for stride, tag in ((4, "125"), (2, "250")):
                keep = set(fam_sorted[::stride])
                sel = np.where(np.isin(families, list(keep)))[0]
                rec = run(
                    f"base|{PRIMARY_VIEW}/L2@delta_dino@N{tag}@within_family",
                    "control",
                    spec_base,
                    views[(PRIMARY_VIEW, "L2")],
                    PRIMARY_TARGET,
                    row_set=f"N{tag}",
                    rowsel=sel,
                )
                curve[tag] = rec["cos"]
                run(
                    f"base+A_STACK|{PRIMARY_VIEW}/L2@delta_dino@N{tag}@within_family",
                    "control",
                    spec_a,
                    views[(PRIMARY_VIEW, "L2")],
                    PRIMARY_TARGET,
                    row_set=f"N{tag}",
                    rowsel=sel,
                )

    # ---- B -> A_text diagnostic (FORBIDDEN as a primary objective) --------- #
    b_to_atext = float("nan")
    with never_fatal("b_to_atext"):
        if budget_left("b_to_atext") and "A2" in feats:
            rec = eval_cell(
                ctx,
                cell_id=f"DIAGNOSTIC_b_to_atext|{PRIMARY_VIEW}/L2",
                role="diagnostic",
                spec=None,
                mem=prim_mem,
                y_full=feats["A2"].astype(np.float32),
                y_name="A2_text",
                rows=rows_all,
                folds=folds_primary,
                cv=PRIMARY_CV,
                row_set="all500",
            )
            rec.pop("_cos_rows")
            rec["flags"].append("TEXT_TARGET_DIAGNOSTIC_ONLY")
            rows.append(rec)
            b_to_atext = rec["cos"]

    # ---- ceiling diagnostic (non-blocking, n=99) -------------------------- #
    # NOTE the `except BaseException`: `build_token_memory` / `build_memview` signal every
    # failure with SystemExit (a BaseException), and the diffceil tree is a DIFFERENT
    # extraction — one mismatched tap_layers/schema_version or one empty view there would
    # otherwise kill the process AFTER the primary cell, the ladder, the gates and the nulls
    # were computed but BEFORE any artifact was written.
    ceil_n, ceil_delta = 0, float("nan")
    if not args.skip_ceiling and budget_left("ceiling") and Path(args.ceiling_cache_root).is_dir():
        try:
            c_clips = [
                c
                for c in data_io.list_clips(
                    args.gt_base, args.ceiling_cache_root, require_cache=True, require_gt=True
                )
                if c.clip_id in set(clip_ids)
            ]
            ceil_n = len(c_clips)
            c_pos = np.array([clip_ids.index(c.clip_id) for c in c_clips])
            ctm = build_token_memory(
                c_clips,
                res_dir,
                args.ceiling_cache_root,
                "diffceil",
                args.workers,
                args.token_cap,
                args.force_build,
            )
            c_view = build_memview(
                ctm.base, ctm.masks[PRIMARY_VIEW], ctm.n_tokens, cols, "L2", "B_ceil"
            )
            c_fam, c_idx = families[c_pos], idxs[c_pos]
            c_folds = run_all._within_family_folds(c_fam, c_idx)
            c_ctx = CellCtx(
                feats={k: v[c_pos] for k, v in feats.items()},
                texts=[arms["texts_full"][i] for i in c_pos],
                families=c_fam,
                idxs=c_idx,
                device=device,
                seeds=seeds,
                max_epochs=args.max_epochs,
                patience=args.patience,
            )
            y_c = tgts[PRIMARY_TARGET][c_pos]
            r_cb = eval_cell(
                c_ctx,
                cell_id="ceiling_base@delta_dino",
                role="diagnostic",
                spec=spec_base,
                mem=None,
                y_full=y_c,
                y_name=PRIMARY_TARGET,
                rows=np.arange(ceil_n),
                folds=c_folds,
                cv=PRIMARY_CV,
                row_set="ceil99",
            )
            r_ch = eval_cell(
                c_ctx,
                cell_id="ceiling_base|B_ceil/L2@delta_dino",
                role="diagnostic",
                spec=spec_base,
                mem=c_view,
                y_full=y_c,
                y_name=PRIMARY_TARGET,
                rows=np.arange(ceil_n),
                folds=c_folds,
                cv=PRIMARY_CV,
                row_set="ceil99",
            )
            for r in (r_cb, r_ch):
                r.pop("_cos_rows")
                rows.append(r)
            ceil_delta = r_ch["cos"] - r_cb["cos"]
        except BaseException as exc:  # noqa: BLE001 - diagnostic, must NEVER block
            warnings.warn(f"[surplus] ceiling diagnostic skipped: {type(exc).__name__}: {exc}")
            arms["flags"].append("CEILING_SKIPPED")
            ceil_n, ceil_delta = 0, float("nan")

    # ---- inference -------------------------------------------------------- #
    d_rows = cos_by_cell[primary_id] - cos_by_cell["base+A_STACK@delta_dino@all500@within_family"]
    inf = family_inference(d_rows, families)
    pool_inf = family_inference(
        cos_by_cell[f"base|{PRIMARY_VIEW}/L2@delta_dino@all500@within_family"]
        - cos_by_cell[f"base|{PRIMARY_VIEW}/L0@delta_dino@all500@within_family"],
        families,
    )
    b_inf = family_inference(
        cos_by_cell[f"base|{PRIMARY_VIEW}/L2@delta_dino@all500@within_family"]
        - cos_by_cell["base@delta_dino@all500@within_family"],
        families,
    )

    # ---- gates ------------------------------------------------------------ #
    train_b = next(
        r["train_cos"]
        for r in rows
        if r["cell_id"] == f"base|{PRIMARY_VIEW}/L2@delta_dino@all500@within_family"
    )
    fit = (
        "capacity_limited"
        if train_b < 0.5
        else "variance_limited"
        if train_b - b_cos > 0.25
        else "saturated"
    )
    curve_flat = bool(
        not np.isnan(curve.get("250", float("nan"))) and abs(curve["500"] - curve["250"]) < 0.01
    )
    # FIT ADEQUACY, like-for-like. The old gate compared `base|B/L2` (2560-d ridge + a
    # dropout-0.3, early-stopped head) against the IN-SAMPLE fit of the `base+A_STACK`
    # ridge — ~8.7k features over 400 rows. In that p >> n regime the wider design fits the
    # train fold at least as well at any alpha, so the gate was effectively always False
    # and the pre-registered NO_SURPLUS verdict was unreachable. Replace it with:
    #   (i) an INTRA-arm check that B demonstrably fits and then fails to generalize, and
    #   (ii) a cross-arm check against arm-A cells that share the SAME ridge stage (base)
    #        and the SAME head class.
    a_head_train_max = float(max(a_head_train)) if a_head_train else float("nan")
    b_overfits = bool(train_b - b_cos > 0.15 or train_b >= 0.90)
    b_vs_a_head = bool(not np.isfinite(a_head_train_max) or train_b >= a_head_train_max - COS_EPS)
    gates = {
        "synth_mean_L0": syn_cos[("mean", "L0")],
        "synth_mean_L2": syn_cos[("mean", "L2")],
        "synth_mean_pass": bool(syn_cos[("mean", "L0")] > 0.90 and syn_cos[("mean", "L2")] > 0.90),
        # a `mean` control that is at ceiling for BOTH rungs is uninformative (the uncentered
        # per-row cosine is dominated by the shared massive-activation component) — reported,
        # not blocking.
        "synth_mean_saturated": bool(syn_cos[("mean", "L0")] > 0.995),
        "synth_quartile_gain": syn_cos[("quart", "L2")] - syn_cos[("quart", "L0")],
        "synth_quartile_pass": bool(syn_cos[("quart", "L2")] - syn_cos[("quart", "L0")] >= 0.20),
        "synth_max_gain": syn_cos[("max", "L2")] - syn_cos[("max", "L0")],
        "synth_max_pass": bool(syn_cos[("max", "L2")] - syn_cos[("max", "L0")] >= 0.20),
        "dominance_L2p_ge_L0": bool(ladder["L2p"] >= ladder["L0"] - COS_EPS),
        "dominance_nested": bool(ladder["L2"] >= ladder["L0"] - COS_EPS and surplus >= -COS_EPS),
        "fit_adequacy": fit,
        "learning_curve": {
            "125": float(curve.get("125", float("nan"))),
            "250": float(curve.get("250", float("nan"))),
            "500": float(curve["500"]),
            "flat_by_250": curve_flat,
        },
        "mde_ok": bool(inf["mde_80"] <= COS_EPS),
        "train_cos_B": float(train_b),
        "train_cos_A_head_max": a_head_train_max,
        "b_overfits": b_overfits,
        "b_vs_a_head_train": b_vs_a_head,
        "b_fit_adequate": bool(b_overfits and b_vs_a_head),
        # descriptive only: NOT like-for-like (head-on-residual vs a 3.4x wider ridge)
        "train_cos_B_ge_A_ridge_DESCRIPTIVE": bool(train_b >= r_a["train_cos"]),
        "ceiling_n": int(ceil_n),
        "ceiling_L2_minus_base": float(ceil_delta),
        "b_to_atext_cos": float(b_to_atext),
    }

    # ---- decision --------------------------------------------------------- #
    a_trainsel = float(r_a["cos"])  # A_STACK is the deterministic, non-test-selected choice
    b_over_base = b_cos - r_base["cos"]
    dec = {
        "primary_cell_id": primary_id,
        "base_cos": r_base["cos"],
        "A_STACK_cos": r_a["cos"],
        "A_ORACLE_cos": a_oracle,
        "A_ORACLE_source": f"{a_oracle_src} (SELECTED_ON_TEST — favours A)",
        "A_TRAINSEL_cos": a_trainsel,
        "B_cos": b_cos,
        "AB_cos": ab_cos,
        "surplus": surplus,
        "surplus_seed_matched": surplus_sm,
        "surplus_vs_oracle": ab_cos - a_oracle,
        "surplus_vs_A6": ab_cos - r_a6["cos"],
        "surplus_cross_family": float(surplus_cross),
        "surplus_len_adjusted": float(surplus_len_adj),
        "surplus_B_img": surplus_by_view.get("B_img", float("nan")),
        "surplus_B_gen": surplus_by_view.get("B_gen", float("nan")),
        "b_over_base": b_over_base,
        "b_over_base_seed_matched": b_over_base_sm,
        "arm_flags": list(arms["flags"]),
        "beats_base": bool(
            b_over_base > COS_EPS
            and b_inf["ci95"][0] > 0
            and nulls["within_family"]["n_draws"] >= MIN_NULL_DRAWS
            # seed-matched: the 1-seed null cannot be compared to a 3-seed ensemble
            and b_over_base_sm > nulls["within_family"]["b_over_base_p95"]
        ),
        "converse": ab_cos - b_cos,
        "pooling_gain_L2_minus_L0": ladder["L2"] - ladder["L0"],
        "pooling_ci95": pool_inf["ci95"],
        "frac_headroom": float(surplus / max(1.0 - r_a["cos"], 1e-6)),
        "ladder": ladder,
    }
    dec = decide(dec, gates, nulls, inf)

    for r in rows:
        r["delta_vs_base"] = r["cos"] - r_base["cos"]
        r["delta_vs_A_STACK"] = r["cos"] - r_a["cos"]
        r["delta_vs_A_ORACLE"] = r["cos"] - a_oracle
        r["delta_vs_L0"] = r["cos"] - ladder.get("L0", float("nan"))
        r["frac_headroom"] = float((r["cos"] - r_a["cos"]) / max(1.0 - r_a["cos"], 1e-6))
        if not r["converged"] and "NOT_CONVERGED" not in r["flags"]:
            r["flags"].append("NOT_CONVERGED")
        if dec["verdict"] == "OPTIMIZATION_FAILURE" and r["role"] == "primary":
            r["flags"].append("OPTIMIZATION_FAILURE")

    results = {
        "meta": {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": platform.node(),
            "elapsed_sec": round(time.time() - t_start, 1),
            "n_clips": n,
            "n_families": int(len(np.unique(families))),
            "splits": {str(k): int(v) for k, v in zip(*np.unique(splits, return_counts=True))},
            "cache_root": args.cache_root,
            "tap_layers": list(TAP_LAYERS_EXPECTED),
            "primary_taps": list(taps),
            "rp_dim": RP_DIM,
            "rp_seed": RP_SEED,
            "F_primary": int(prim_mem.f_dim),
            "token_cap": int(args.token_cap),
            "n_subsampled_clips": int(tm.meta["n_subsampled_clips"]),
            "view_len_stats": tm.meta["view_len_stats"],
            "n_answer_gt_768": int((tm.num_answer > 768).sum()),
            "arm_a_available": arms["available"],
            "n_params_head": int(np_ref),
            "cos_eps": COS_EPS,
            "seeds": list(seeds),
            "build_config_hash": tm.meta["config_hash"],
            "prereg_sha256": prereg_sha,
            "flags": arms["flags"],
            "dropped_clip_ids": [],
        },
        "prereg": prereg,
        "rows": rows,
        "nulls": nulls,
        "inference": inf,
        "gates": gates,
        "decision": dec,
    }
    (res_dir / "surplus_test_results.json").write_text(json.dumps(results, indent=2, default=float))
    write_report(res_dir / "REPORT.md", results)
    print_summary(results)
    print(f"[surplus] wrote {res_dir}/surplus_test_results.json + REPORT.md", flush=True)


if __name__ == "__main__":
    main()
