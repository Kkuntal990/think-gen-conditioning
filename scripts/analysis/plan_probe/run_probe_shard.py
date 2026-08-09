#!/usr/bin/env python
"""One shard of the Phase-1 probe: a single (stage x permutation-slice) unit of work.

The probe is embarrassingly parallel in two directions that the single-pod runner threw
away: PF-0's lattice cells are independent of each other, and the permutation draws inside
any one test are independent. Run sequentially that was ~12 CPU-hours; sharded it is ~35
minutes of wall clock on ordinary CPU pods, which cost nothing against the GPU quota.

Each shard writes ``{s_raw, null[...]}`` for its slice. ``combine_probe.py`` merges the null
draws and computes the statistic exactly as the sequential runner would — permutation draws
are exchangeable, so pooling slices is identical to computing them in one process.

Usage:
    # PF-0 lattice cell
    python run_probe_shard.py --features F.npz --out shard.json \\
        --stage pf0 --centering raw --rank 32 --perm-shard 0 --perm-shards 4
    # a test, once PF-0 has selected rank/centering
    python run_probe_shard.py --features F.npz --out shard.json \\
        --stage test --which B --centering family_mean --rank 32 \\
        --perm-shard 0 --perm-shards 4 --n-perm 1000
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from run_plan_probe import cv_cosines_fast, fold_alphas, prepare_x_folds  # noqa: I001

from think_gen.planprobe.folds import within_family_derangement, within_family_permutations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

STAGES = ("pf0", "test")
WHICH = (
    "A",
    "B",
    "C",
    "sham",
    # Diagnostics added after Test A failed at z=-0.14 while PF-0 passed at z=+18.
    # PF-0 validated picture->picture, which is nearly free; every test that crosses from
    # model-internals into picture space fails. These localise the break.
    "A_text",  # oracle TEXT -> picture. Does language reach this target AT ALL?
    "A_selftext",  # oracle hidden -> oracle's OWN text. Same-modality readout control.
    "C_text",  # blind TEXT -> oracle TEXT. The baseline Test C must beat.
    "C_sum",  # blind SUMMARY-only hidden -> oracle SUMMARY-only hidden.
    "sham_text",  # blind TEXT -> a SIBLING's oracle TEXT.
    # THE PROPERLY-TARGETED THESIS TEST. A_text showed the DINOv2 picture target is
    # unreachable from language (z=1.51 even for the known-good oracle text), which voided
    # Tests A and B. The oracle SUMMARY is the future fact stated in words: future-specific by
    # construction AND language-reachable. Scoring a hidden source and a text source against
    # the SAME target asks the only question that matters — does the internal state carry
    # future content the writing throws away?
    "D_hidden",  # blind HIDDEN -> oracle SUMMARY
    "D_text",  # blind TEXT   -> oracle SUMMARY  (the baseline D_hidden must beat)
    "D_hidden_sham",  # blind HIDDEN -> a SIBLING's oracle SUMMARY
    "D_text_sham",  # blind TEXT   -> a SIBLING's oracle SUMMARY
    # ---- 2x2 MODALITY DIAGNOSTIC (added 2026-08-08, owner objection) -------------------
    # D_hidden vs D_text is NOT a fair race: both are scored against a TEXT target, so the
    # text source is same-modality (shared surface form with the oracle summary, much of it
    # re-describing the FIRST frame) and already lives in the target's embedding space.
    # Completing the 2x2 settles it. With target = oracle HIDDEN the advantage flips to the
    # hidden source, so:
    #   if hidden wins on X_oracle AND text wins on TEXTSUM_oracle -> pure home-field
    #      advantage, and NEITHER column licenses a claim about content.
    #   if hidden loses on BOTH targets -> the original reading survives.
    # Row "hidden": C (-> X_oracle) and D_hidden (-> TEXTSUM_oracle) already exist.
    # Row "text": D_text (-> TEXTSUM_oracle) exists; this is the missing cell.
    "E_text_to_oracle_hidden",  # blind TEXT -> oracle HIDDEN
    "E_text_to_oracle_hidden_sham",  # blind TEXT -> a SIBLING's oracle HIDDEN
)


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--which", choices=WHICH, default="B")
    p.add_argument("--centering", choices=("raw", "family_mean"), required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--perm-shard", type=int, default=0)
    p.add_argument("--perm-shards", type=int, default=1)
    p.add_argument("--n-perm", type=int, required=True)
    return p.parse_args()


def source_and_target(
    d: dict[str, np.ndarray], stage: str, which: str, families: list[str]
) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Pick (source, target) for this shard's stage.

    Args:
        d: Loaded features npz.
        stage: ``pf0`` or ``test``.
        which: Which test, when ``stage == "test"``.
        families: Family label per row.

    Returns:
        ``(x, y, perm_seed, label)``. PF-0 uses the known-perfect source (an embedding of the
        true final frame) and never touches arm data, which is what makes selecting the rank
        there free of circularity.
    """
    if stage == "pf0":
        return d["PERFECT"], d["Y"], 0, "pf0"
    if which == "A":
        return d["X_oracle"], d["Y"], 0, "A_oracle_future"
    if which == "B":
        return d["X_blind"], d["Y"], 0, "B_blind_future"
    if which == "C":
        return d["X_blind"], d["X_oracle"], 0, "C_blind_oracle"
    if which == "A_text":
        return d["TEXT_oracle"], d["Y"], 0, "A_text_future"
    if which == "A_selftext":
        return d["X_oracle"], d["TEXT_oracle"], 0, "A_oracle_selftext"
    if which == "C_text":
        # THE decisive comparison. Blind text is known useless downstream (-0.006 on VBVR).
        # If blind->oracle agreement is no bigger in hidden space than here, the hidden states
        # carry nothing the words do not, and hidden-state conditioning has no headroom.
        return d["TEXT_blind"], d["TEXT_oracle"], 0, "C_text"
    if which == "C_sum":
        return d["TEXTSUM_blind"], d["TEXTSUM_oracle"], 0, "C_summary"
    if which == "D_hidden":
        return d["X_blind"], d["TEXTSUM_oracle"], 0, "D_hidden_to_oracle_summary"
    if which == "D_text":
        return d["TEXT_blind"], d["TEXTSUM_oracle"], 0, "D_text_to_oracle_summary"
    if which == "D_hidden_sham":
        der = within_family_derangement(families, seed=11)
        return d["X_blind"], d["TEXTSUM_oracle"][der], 11, "D_hidden_sham"
    if which == "D_text_sham":
        der = within_family_derangement(families, seed=11)
        return d["TEXT_blind"], d["TEXTSUM_oracle"][der], 11, "D_text_sham"
    if which == "E_text_to_oracle_hidden":
        # The 2x2's missing cell: a TEXT source against a HIDDEN target, i.e. text playing
        # AWAY. Compare against C (hidden -> hidden, hidden at home).
        return d["TEXT_blind"], d["X_oracle"], 0, "E_text_to_oracle_hidden"
    if which == "E_text_to_oracle_hidden_sham":
        der = within_family_derangement(families, seed=11)
        return d["TEXT_blind"], d["X_oracle"][der], 11, "E_text_to_oracle_hidden_sham"
    if which == "sham_text":
        der = within_family_derangement(families, seed=11)
        return d["TEXT_blind"], d["TEXT_oracle"][der], 11, "C_text_sham"
    # sham: blind vs a SIBLING's oracle representation, isolating the shared
    # prompt/first-frame component that Test C would otherwise be credited for.
    derange = within_family_derangement(families, seed=11)
    return d["X_blind"], d["X_oracle"][derange], 11, "C_sham"


def main() -> None:
    """Compute this shard's observed statistic and its slice of the permutation null."""
    args = parse_args()
    d = np.load(args.features, allow_pickle=True)
    families = [str(f) for f in d["families"]]
    b = d["B"]
    x, y, perm_seed, label = source_and_target(d, args.stage, args.which, families)

    alphas = fold_alphas(y, b, families, args.centering)
    prepared = prepare_x_folds(x, b, families, alphas)

    obs = cv_cosines_fast(prepared, y, b, families, args.rank, args.centering, alphas)
    s_raw = float(obs.mean())

    # Deterministic full table, then take this shard's stride. Every shard therefore draws
    # from the same 1000-draw sequence the sequential runner would have used.
    table = within_family_permutations(families, n_perm=args.n_perm, seed=perm_seed)
    mine = table[args.perm_shard :: args.perm_shards]
    null = np.empty(len(mine))
    for i, perm in enumerate(mine):
        null[i] = float(
            cv_cosines_fast(
                prepared, y[perm], b, families, args.rank, args.centering, alphas
            ).mean()
        )
        if (i + 1) % 25 == 0:
            logger.info("%s shard %d: %d/%d draws", label, args.perm_shard, i + 1, len(mine))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "label": label,
                "stage": args.stage,
                "which": args.which,
                "centering": args.centering,
                "rank": args.rank,
                "perm_shard": args.perm_shard,
                "perm_shards": args.perm_shards,
                "n_perm_total": args.n_perm,
                "s_raw": s_raw,
                "null": null.tolist(),
                "n": len(families),
                "n_families": len(set(families)),
                "per_clip": obs.tolist(),
            }
        )
    )
    logger.info(
        "=== PROBE_SHARD_DONE %s shard=%d draws=%d s_raw=%+.4f ===",
        label,
        args.perm_shard,
        len(null),
        s_raw,
    )


if __name__ == "__main__":
    main()
