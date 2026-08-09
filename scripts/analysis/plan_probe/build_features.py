#!/usr/bin/env python
"""Assemble the probe design matrix from extracted caches + encoded targets.

Joins the per-arm hidden-state caches with the DINOv2 targets and emits the single npz that
``run_plan_probe.py`` consumes. Three things it refuses to do quietly:

* **Join mismatched arms.** ``assert_parity`` compares the manifests stamped into every
  cache file, so a half-re-extracted or differently-configured arm is a hard error.
* **Use image tokens.** Only the *generated* span is in the cache at all, and only the
  committed answer tail is pooled. The oracle's view of the true final frame cannot reach
  the features.
* **Silently drop clips.** Any clip missing from either arm, or with no committed answer,
  is reported and excluded; the counts appear in the output.

The fold-dependent steps (centering, RMS scale, residualization) are NOT done here — they
belong inside the CV loop and doing them now would leak test rows into training. This
script performs only the fit-free parts: answer-span location, binning and the seeded
projection.

Usage:
    python build_features.py --cache-root ... --targets targets.npz --out features.npz
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np

from think_gen import planprobe as C
from think_gen.planprobe.parity import ParityManifest, assert_parity
from think_gen.planprobe.represent import build_rp, pool_answer_bins

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blind-arm", default="blind")
    p.add_argument("--oracle-arm", default="oracle_a")
    return p.parse_args()


def cache_path(root: Path, arm: str, video_rel: str) -> Path:
    """Per-clip cache path for an arm."""
    return root / arm / Path(video_rel).with_suffix(".pt")


def load_clip(path: Path) -> dict[str, Any] | None:
    """Load one cache file, or None if absent/unreadable.

    Args:
        path: Cache file.

    Returns:
        The record dict, or None.
    """
    import torch

    if not path.exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 — a corrupt file must be reported, not fatal
        logger.warning("unreadable %s: %s", path, exc)
        return None


def features_for(rec: dict[str, Any], rp: np.ndarray) -> np.ndarray | None:
    """Pool a clip's committed answer tail into the projected feature vector.

    Args:
        rec: Cache record.
        rp: Fit-free projection from :func:`build_rp`.

    Returns:
        ``[n_taps * n_bins * k]`` features, or None when there is no committed answer.
    """
    span = rec["answer_span"]
    if not span.get("closed") or span.get("n_tokens", 0) <= 0:
        return None
    hidden = rec["gen_hidden"]
    arr = hidden.to(dtype=__import__("torch").float32).numpy()
    ans = arr[:, span["start"] : span["end"], :]
    if ans.shape[1] == 0:
        return None
    pooled = pool_answer_bins(ans, C.N_BINS)  # [taps, bins, d]
    return (pooled @ rp).reshape(-1)


def main() -> None:
    """Build and write the features npz."""
    args = parse_args()
    tg = np.load(args.targets, allow_pickle=True)
    videos = [str(v) for v in tg["videos"]]
    fam_by_video = dict(zip(videos, [str(f) for f in tg["families"]]))
    y_by_video = dict(zip(videos, tg["Y"]))
    b_by_video = dict(zip(videos, tg["B"]))
    perfect_by_video = dict(zip(videos, tg["PERFECT"]))
    logger.info("targets: %d clips, saturation cos=%.4f", len(videos), float(tg["saturation_cos"]))

    rp = build_rp(C.RP_SEED, C.D_VLM, C.RP_DIM)

    kept, x_blind, x_oracle = [], [], []
    manifests: dict[str, ParityManifest] = {}
    seen_hashes: dict[str, dict[str, int]] = {}
    gpu_seen: dict[str, dict[str, int]] = {}
    missing = {"blind": 0, "oracle": 0, "unclosed": 0}

    for v in videos:
        rb = load_clip(cache_path(args.cache_root, args.blind_arm, v))
        ro = load_clip(cache_path(args.cache_root, args.oracle_arm, v))
        if rb is None:
            missing["blind"] += 1
            continue
        if ro is None:
            missing["oracle"] += 1
            continue
        fb, fo = features_for(rb, rp), features_for(ro, rp)
        if fb is None or fo is None:
            missing["unclosed"] += 1
            continue
        # EVERY record is checked, not one sample per arm. Sampling the first record would
        # miss the realistic failure — a shard resumed with edited flags writing into a
        # half-populated cache dir — which is the exact thing this guard exists to catch.
        for arm_key, rec in (("blind", rb), ("oracle", ro)):
            m = ParityManifest(
                arm=rec["arm"],
                parity_hash=rec["parity_hash"],
                arm_hash=rec["arm_hash"],
                gpu_product=rec["gpu_product"],
                lib_versions=rec["lib_versions"],
                parity_overridden=rec.get("parity_overridden", False),
            )
            manifests.setdefault(arm_key, m)
            seen_hashes.setdefault(arm_key, {})
            seen_hashes[arm_key].setdefault(m.parity_hash, 0)
            seen_hashes[arm_key][m.parity_hash] += 1
            gpu_seen.setdefault(arm_key, {})
            gpu_seen[arm_key].setdefault(m.gpu_product, 0)
            gpu_seen[arm_key][m.gpu_product] += 1
            if m.parity_overridden:
                raise SystemExit(
                    f"{v} in arm {arm_key} was extracted with --unsafe-override; "
                    "the cache is poisoned and may not be used."
                )
        kept.append(v)
        x_blind.append(fb)
        x_oracle.append(fo)

    if not kept:
        raise SystemExit("no clips had features in BOTH arms; nothing to build")

    # Hard error rather than a warning: joining arms from different pipelines is exactly the
    # failure a manifest-only check would let through.
    assert_parity(list(manifests.values()))

    # Within-arm uniformity. A single arm whose shards disagree on parity_hash is a corrupt
    # cache even if the cross-arm comparison happens to pass on the sampled records.
    for arm_key, counts in seen_hashes.items():
        if len(counts) > 1:
            raise SystemExit(
                f"arm {arm_key} has {len(counts)} DIFFERENT parity hashes across its clips "
                f"({ {h[:12]: n for h, n in counts.items()} }) — the cache was written by "
                "inconsistent runs. Re-extract the arm."
            )
    logger.info("parity OK: %s", {k: m.parity_hash[:12] for k, m in manifests.items()})
    for arm_key, counts in gpu_seen.items():
        if len(counts) > 1:
            # NOT fatal for same-architecture variants (A100 SXM4 vs PCIe share GA100 and
            # give identical bf16 arithmetic), but it must be visible in the record rather
            # than discovered later. A cross-ARCHITECTURE mix (A100 vs H100) can genuinely
            # shift numerics and would deflate the Test C reliability ceiling.
            logger.info("NOTE arm %s spans GPU products: %s", arm_key, counts)
        else:
            logger.info("arm %s GPU: %s", arm_key, next(iter(counts)))

    out = {
        "videos": np.array(kept),
        "families": np.array([fam_by_video[v] for v in kept]),
        "X_blind": np.vstack(x_blind).astype(np.float32),
        "X_oracle": np.vstack(x_oracle).astype(np.float32),
        "Y": np.vstack([y_by_video[v] for v in kept]).astype(np.float32),
        "B": np.vstack([b_by_video[v] for v in kept]).astype(np.float32),
        "PERFECT": np.vstack([perfect_by_video[v] for v in kept]).astype(np.float32),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)

    logger.info(
        "kept %d clips / %d families | excluded: blind-missing=%d oracle-missing=%d unclosed=%d",
        len(kept),
        len(set(out["families"].tolist())),
        missing["blind"],
        missing["oracle"],
        missing["unclosed"],
    )
    logger.info(
        "X_blind %s  X_oracle %s  Y %s  B %s",
        out["X_blind"].shape,
        out["X_oracle"].shape,
        out["Y"].shape,
        out["B"].shape,
    )
    logger.info("=== BUILD_FEATURES_DONE -> %s ===", args.out)


if __name__ == "__main__":
    main()
