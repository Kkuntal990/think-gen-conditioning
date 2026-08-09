#!/usr/bin/env python
"""Incremental probe: does the HIDDEN state add anything ON TOP OF the text?

Why this test and not ``D_hidden`` vs ``D_text``. Scoring a hidden source and a text source
against the same *text* target is not a fair race — the 2x2 diagnostic measured a ~6x swing in
the hidden/text ratio caused by nothing but the target's modality (hidden is AHEAD against a
hidden target, 5.1x behind against a text target). Any "which representation is better" claim
is therefore about the target, not the representations.

The incremental framing sidesteps that entirely. Text becomes the **baseline**, not the
competitor, and the question is the one a text+hidden conditioning design actually needs
answered:

    delta = R([text (+) hidden]) - R([text])

If ``delta`` is null, the hidden state is redundant given the words and there is no headroom
for wiring internals into the DiT alongside the plan text. If positive, the internals carry
future-relevant structure the writing throws away.

**The null is a CONDITIONAL permutation.** Permuting the target would test "does the combined
source predict the target", which text alone already does — a trivially-passing control. Instead
only the HIDDEN block is permuted within family, keeping text and target aligned. That is exactly
H0: *hidden adds nothing beyond text*. ``R([text])`` does not depend on the draw, so it is
computed once.

Block scaling: the two blocks are normalised to equal mean-square before concatenation, so
neither dominates the PLS weighting by sheer scale. The same scaling is applied to the observed
and every permuted draw, so it affects power only, never validity.

Note this cannot reuse ``prepare_x_folds``' hoisting: that optimisation is valid only when the
permutation touches Y. Here X changes per draw, so the fold SVDs are recomputed — the reason
draws are dearer than in the y-permuted tests.

Usage:
    python run_incremental_probe.py --features F.npz --out incr.json \\
        --target TEXTSUM_oracle --centering raw --rank 64 --n-perm 500
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from run_plan_probe import cv_cosines_fast, fold_alphas, prepare_x_folds  # noqa: I001

from think_gen.planprobe.folds import within_family_permutations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODES = ("hidden_over_text", "text_over_hidden")


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", default="TEXTSUM_oracle")
    p.add_argument("--mode", default="hidden_over_text", choices=MODES)
    p.add_argument("--centering", choices=("raw", "family_mean"), required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--n-perm", type=int, required=True)
    p.add_argument("--perm-seed", type=int, default=0)
    return p.parse_args()


def equal_scale(block: np.ndarray) -> np.ndarray:
    """Scale a block to unit mean-square so concatenation is not dominated by raw magnitude.

    Args:
        block: ``[n, p]`` feature block.

    Returns:
        The block divided by its root-mean-square entry (unchanged if that is ~0).
    """
    rms = float(np.sqrt(np.mean(np.square(block.astype(np.float64)))))
    return block / rms if rms > 1e-12 else block


def readout(
    x: np.ndarray,
    y: np.ndarray,
    b: np.ndarray,
    families: list[str],
    rank: int,
    center: str,
    alphas: list[float],
) -> float:
    """Cross-fitted mean per-clip cosine for one source matrix.

    Args:
        x: ``[n, p]`` source.
        y: ``[n, q]`` target.
        b: ``[n, r]`` nuisance block.
        families: Family label per row.
        rank: PLS rank.
        center: Target centering.
        alphas: Per-fold ridge alphas (fixed across draws).

    Returns:
        Mean cosine over clips.
    """
    prepared = prepare_x_folds(x, b, families, alphas)
    return float(cv_cosines_fast(prepared, y, b, families, rank, center, alphas).mean())


def main() -> None:
    """Compute the increment and its conditional-permutation null."""
    args = parse_args()
    d = np.load(args.features, allow_pickle=True)
    families = [str(f) for f in d["families"]]
    b = d["B"]
    y = d[args.target]

    text = equal_scale(d["TEXT_blind"])
    hidden = equal_scale(d["X_blind"])
    if args.mode == "hidden_over_text":
        base, extra, label = text, hidden, "hidden_over_text"
    else:
        base, extra, label = hidden, text, "text_over_hidden"

    alphas = fold_alphas(y, b, families, args.centering)
    r_base = readout(base, y, b, families, args.rank, args.centering, alphas)
    r_full = readout(np.hstack([base, extra]), y, b, families, args.rank, args.centering, alphas)
    obs = r_full - r_base
    logger.info(
        "%s -> %s | R(base)=%+.4f R(base+extra)=%+.4f  observed increment=%+.4f",
        label,
        args.target,
        r_base,
        r_full,
        obs,
    )

    # H0: the EXTRA block adds nothing beyond base. Permute only that block, within family;
    # base and target stay aligned, so base's own predictive power is held fixed.
    table = within_family_permutations(families, n_perm=args.n_perm, seed=args.perm_seed)
    null = np.empty(len(table))
    t0 = time.time()
    for i, perm in enumerate(table):
        null[i] = (
            readout(
                np.hstack([base, extra[perm]]),
                y,
                b,
                families,
                args.rank,
                args.centering,
                alphas,
            )
            - r_base
        )
        if (i + 1) % 10 == 0:
            rate = (i + 1) / (time.time() - t0)
            logger.info(
                "%s: %d/%d draws (%.2f/s, ETA %.1f min)",
                label,
                i + 1,
                len(table),
                rate,
                (len(table) - i - 1) / max(rate, 1e-9) / 60.0,
            )

    mu, sd = float(null.mean()), float(null.std())
    z = (obs - mu) / sd if sd > 0 else float("nan")
    # One-sided: does the extra block ADD signal?
    p_one = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "label": label,
                "target": args.target,
                "centering": args.centering,
                "rank": args.rank,
                "r_base": r_base,
                "r_full": r_full,
                "increment": obs,
                "null_mu": mu,
                "null_sd": sd,
                "z": z,
                "p_one_sided": p_one,
                "n_perm": len(null),
                "n": len(families),
                "n_families": len(set(families)),
                "null": null.tolist(),
            },
            indent=2,
        )
    )
    logger.info(
        "=== INCREMENTAL_DONE %s target=%s increment=%+.4f null_mu=%+.4f z=%+.2f p=%.4f ===",
        label,
        args.target,
        obs,
        mu,
        z,
        p_one,
    )


if __name__ == "__main__":
    main()
