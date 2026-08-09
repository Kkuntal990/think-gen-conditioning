#!/usr/bin/env python
"""Verify a re-score against its pre-fix backup: recovered clips vs. drifted clips.

Why this exists. Two EvalKit defects booked clips as score **0.0** instead of failing
loudly — cv2 5.x changed ``HoughLinesP`` to return ``(N,4)`` instead of ``(N,1,4)`` (so
``x1,y1,x2,y2 = line[0]`` raises), and ``Out_of_Domain_50_part1.py`` calls
``safe_distance()`` without importing it. Both were fixed by pinning ``opencv-python<5``
and adding the missing import, then re-scoring the existing videos.

A re-score is only trustworthy if it is **surgical**: clips that already worked must score
*identically*, and only the crashed ones may move. That is the difference between "we fixed
a crash" and "we quietly redefined the metric." This script checks exactly that, and is the
gate to run before believing any number a re-score produces.

Usage:
    python verify_rescore.py --before <run>.PRE-EVALKIT-FIX/<run>_vbvr_results.json \\
                             --after  <run>/<run>_vbvr_results.json [--tol 1e-9]
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

ZERO_TOL = 1e-12


@dataclass
class RescoreReport:
    """Outcome of comparing a pre-fix and post-fix scoring of the same videos.

    Attributes:
        n_before: Clips scored in the pre-fix run.
        n_after: Clips scored in the post-fix run.
        recovered: Clips that were 0.0 before and non-zero after (the crash fix working).
        still_zero: Clips that are 0.0 in both runs (genuine zeros, or an unfixed crash).
        newly_zero: Clips that scored non-zero before and 0.0 after — a regression.
        drifted: Clips non-zero in both runs whose score moved by more than ``tol``.
        max_drift: Largest absolute change among clips non-zero in both runs.
        mean_before: Mean score over the intersection, pre-fix.
        mean_after: Mean score over the intersection, post-fix.
    """

    n_before: int
    n_after: int
    recovered: list[tuple[str, float]] = field(default_factory=list)
    still_zero: list[str] = field(default_factory=list)
    newly_zero: list[tuple[str, float]] = field(default_factory=list)
    drifted: list[tuple[str, float, float]] = field(default_factory=list)
    max_drift: float = 0.0
    mean_before: float = 0.0
    mean_after: float = 0.0

    @property
    def is_surgical(self) -> bool:
        """True when the fix only ever raised crashed clips and never perturbed working ones."""
        return not self.drifted and not self.newly_zero

    def to_dict(self) -> dict[str, Any]:
        """Serialise the report for logging or downstream comparison."""
        return {
            "n_before": self.n_before,
            "n_after": self.n_after,
            "n_recovered": len(self.recovered),
            "n_still_zero": len(self.still_zero),
            "n_newly_zero": len(self.newly_zero),
            "n_drifted": len(self.drifted),
            "max_drift": self.max_drift,
            "mean_before": self.mean_before,
            "mean_after": self.mean_after,
            "mean_delta": self.mean_after - self.mean_before,
            "is_surgical": self.is_surgical,
        }


def sample_key(sample: dict[str, Any]) -> str:
    """Stable per-clip key: ``split/task/file``, independent of the run's output root.

    Args:
        sample: One entry of the EvalKit results ``samples`` list.

    Returns:
        The last three path components of the clip's ``video_path``, joined by ``/``.
    """
    return "/".join(Path(sample["video_path"]).parts[-3:])


def load_scores(path: Path) -> dict[str, float]:
    """Load per-clip scores from an EvalKit ``<run>_vbvr_results.json``.

    Args:
        path: Path to the results JSON.

    Returns:
        Mapping of ``split/task/file`` to that clip's score.
    """
    data = json.loads(path.read_text())
    return {sample_key(s): float(s["score"]) for s in data["samples"] if "score" in s}


def compare(before: dict[str, float], after: dict[str, float], tol: float) -> RescoreReport:
    """Classify every clip as recovered, still-zero, newly-zero or drifted.

    Args:
        before: Per-clip scores from the pre-fix run.
        after: Per-clip scores from the post-fix run.
        tol: Absolute tolerance below which a change in a working clip is treated as equal.

    Returns:
        A populated :class:`RescoreReport`.
    """
    report = RescoreReport(n_before=len(before), n_after=len(after))
    shared = sorted(set(before) & set(after))

    for key in shared:
        b, a = before[key], after[key]
        b_zero, a_zero = abs(b) <= ZERO_TOL, abs(a) <= ZERO_TOL
        if b_zero and not a_zero:
            report.recovered.append((key, a))
        elif b_zero and a_zero:
            report.still_zero.append(key)
        elif a_zero and not b_zero:
            report.newly_zero.append((key, b))
        else:
            delta = abs(a - b)
            report.max_drift = max(report.max_drift, delta)
            if delta > tol:
                report.drifted.append((key, b, a))

    if shared:
        report.mean_before = sum(before[k] for k in shared) / len(shared)
        report.mean_after = sum(after[k] for k in shared) / len(shared)
    return report


def family_of(key: str) -> str:
    """Extract the generator/task family from a clip key (``split/task/file``).

    Args:
        key: A clip key produced by :func:`sample_key`.

    Returns:
        The task component, or the whole key if it has no task component.
    """
    parts = key.split("/")
    return parts[1] if len(parts) >= 2 else key


def main() -> None:
    """Compare a pre-fix and post-fix scoring run and report whether the fix was surgical."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True, help="pre-fix results JSON")
    parser.add_argument("--after", type=Path, required=True, help="post-fix results JSON")
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-9,
        help="tolerance for calling a working clip unchanged (default 1e-9)",
    )
    args = parser.parse_args()

    report = compare(load_scores(args.before), load_scores(args.after), args.tol)

    logger.info("clips: %d before, %d after", report.n_before, report.n_after)
    logger.info("RECOVERED (0.0 -> non-zero): %d", len(report.recovered))
    by_family: dict[str, list[float]] = {}
    for key, score in report.recovered:
        by_family.setdefault(family_of(key), []).append(score)
    for fam in sorted(by_family):
        scores = by_family[fam]
        logger.info("    %-28s %2d clips, mean %.4f", fam, len(scores), sum(scores) / len(scores))

    logger.info("still zero in both:          %d", len(report.still_zero))
    logger.info("NEWLY zero (regression):     %d", len(report.newly_zero))
    for key, before_score in report.newly_zero[:10]:
        logger.info("    %s was %.4f", key, before_score)

    logger.info(
        "drifted among working clips: %d (max |delta| %.3e)",
        len(report.drifted),
        report.max_drift,
    )
    for key, b, a in report.drifted[:10]:
        logger.info("    %s %.6f -> %.6f", key, b, a)

    logger.info(
        "mean over shared clips: %.4f -> %.4f (%+.4f)",
        report.mean_before,
        report.mean_after,
        report.mean_after - report.mean_before,
    )

    if report.is_surgical:
        logger.info("VERDICT: SURGICAL — only crashed clips moved; working clips bit-identical.")
    else:
        logger.info(
            "VERDICT: NOT SURGICAL — %d drifted, %d newly zero. The re-score changed the "
            "metric, not just the crashes. Do NOT compare across the fix.",
            len(report.drifted),
            len(report.newly_zero),
        )


if __name__ == "__main__":
    main()
