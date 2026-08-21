#!/usr/bin/env python
"""Family-clustered PAIRED significance test for two VBVR-Bench arms (CPU-only).

Why this exists. Every arm comparison in this project has been made by differencing two
AGGREGATE mean_scores — 0.5350 vs 0.5866, 0.6085 vs 0.6212 — against a remembered
"~±0.039 clustered noise band". That band is an UNPAIRED standard error: it includes the
variance of clip difficulty, which is identical in both arms because both arms generate
the SAME 500 bench clips. Differencing per clip removes it.

This matters now because of what we are about to measure. BindWeave's entire MLLM
contribution is +2.45 points on its benchmark = **+0.0245 on our 0-1 scale**, and ELLA's
gains are of the same order. If our detection floor really is ±0.039 we cannot see a
BindWeave-sized effect at all, and the perception arm would be unfalsifiable before it
starts. So the first output of this script is not a p-value, it is **the paired SE** —
the number that says what size of effect this benchmark can resolve at n=500.

Method:

* **Pairing.** Join the two arms on ``(folder, video_file)``. Only clips present in BOTH
  are used, and a mismatch is reported rather than silently dropped.
* **Clustering.** Scores are NOT independent across clips: the 500 bench clips come from
  100 generator families, and clips from one family share a generator, a renderer and a
  rule-based evaluator. Treating them as independent understates the SE. So the bootstrap
  resamples FAMILIES (``task_name``) with replacement, carrying each family's clips along
  — the standard cluster bootstrap.
* **Statistic.** Mean paired difference, overall and per split. The CI is the percentile
  interval of the cluster bootstrap; the sign convention is ``arm_a - arm_b``.

The script also reports ``se_ratio = se_unpaired / se_paired``, i.e. how much power the
pairing actually buys on this data. That is the number that decides whether n=500 with one
seed is enough, or whether the perception arm needs multiple seeds per clip (seed noise
falls as 1/sqrt(k)).

CAVEAT ON PROVENANCE (this script cannot check it for you). VBVR-EvalKit results were
re-scored on 2026-08-03 after a cv2/numpy pin change. Numbers produced before that are NOT
comparable to numbers produced after, and arms also differ in PLANNER SCALE (8B vs 32B).
Differencing across either boundary manufactures findings. Pass ``--label-a``/``--label-b``
with the provenance you have verified, and it is echoed into the report.

Usage (on the cheap monitor pod — no GPU, no PVC writes needed):

    python paired_significance.py \\
        --root /outputs/tools/VBVR-EvalKit/evaluation_results \\
        --arm-a vlmcond-q32ba-s24990 --arm-b ti2v5b-lora-100k \\
        --out /tmp/paired_runA_vs_plainlora.json
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Bootstrap replicates. 10_000 makes the 2.5/97.5 percentiles stable to ~1e-4 on 100
# clusters, which is well below any effect size we care about, and still runs in seconds.
N_BOOTSTRAP = 10_000
# Fixed seed: this is an analysis of frozen artifacts, so the same inputs must always give
# the same interval. A drifting CI would be indistinguishable from a real change.
SEED = 20260817
# Split labels as EvalKit writes them.
SPLIT_ID = "In_Domain"
SPLIT_OOD = "Out_of_Domain"


@dataclass
class SplitResult:
    """Paired statistics for one split (or for the pooled set).

    Attributes:
        name: Split label, or ``"Overall"``.
        n_clips: Number of paired clips.
        n_families: Number of distinct generator families (bootstrap clusters).
        mean_a: Mean score of arm A.
        mean_b: Mean score of arm B.
        delta: ``mean_a - mean_b``.
        se_paired: Family-clustered SE of the paired difference.
        ci_low: 2.5th percentile of the bootstrap distribution of ``delta``.
        ci_high: 97.5th percentile.
        se_unpaired: Family-clustered SE of the difference of two INDEPENDENT means, i.e.
            what we were quoting before pairing. Reported for comparison only.
        se_ratio: ``se_unpaired / se_paired`` — the power the pairing buys.
        p_two_sided: Fraction of bootstrap replicates whose sign differs from ``delta``,
            doubled. A bootstrap-percentile p-value, not an exact test.
        significant: Whether the 95% CI excludes zero.
    """

    name: str
    n_clips: int
    n_families: int
    mean_a: float
    mean_b: float
    delta: float
    se_paired: float
    ci_low: float
    ci_high: float
    se_unpaired: float
    se_ratio: float
    p_two_sided: float
    significant: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-able view."""
        return asdict(self)


@dataclass
class PairedReport:
    """Full comparison of two arms.

    Attributes:
        arm_a: Directory name of arm A.
        arm_b: Directory name of arm B.
        label_a: Caller-supplied provenance for arm A.
        label_b: Caller-supplied provenance for arm B.
        n_only_a: Clips scored in A but absent from B.
        n_only_b: Clips scored in B but absent from A.
        splits: One :class:`SplitResult` per split plus ``Overall``.
        min_detectable_effect: ``2 * se_paired`` on the Overall row — the rough smallest
            delta this benchmark can call at n=500, one seed.
    """

    arm_a: str
    arm_b: str
    label_a: str
    label_b: str
    n_only_a: int
    n_only_b: int
    splits: list[SplitResult] = field(default_factory=list)
    min_detectable_effect: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-able view."""
        out = asdict(self)
        out["splits"] = [s.to_dict() for s in self.splits]
        return out


def load_arm(root: Path, arm: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load one arm's per-clip scores, keyed by clip.

    Args:
        root: EvalKit ``evaluation_results`` directory.
        arm: Sub-directory name for the arm.

    Returns:
        ``{(folder, task_name, video_file): {"score", "task_name", "split"}}``.

    The key MUST include ``task_name``. ``video_file`` is only unique WITHIN a family —
    every one of the 100 generators emits ``00000.mp4``..``00004.mp4`` — so keying on
    ``(folder, video_file)`` silently collapses 500 samples into 10 and the whole test
    then runs on 10 clips and 2 clusters without erroring.

    Raises:
        FileNotFoundError: No ``*_vbvr_results.json`` under ``root/arm``.
    """
    arm_dir = root / arm
    candidates = sorted(arm_dir.glob("*_vbvr_results.json"))
    if not candidates:
        raise FileNotFoundError(f"no *_vbvr_results.json under {arm_dir}")
    if len(candidates) > 1:
        logger.warning("%s: %d result files, using %s", arm, len(candidates), candidates[0].name)
    data = json.loads(candidates[0].read_text())
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for s in data["samples"]:
        out[(s["folder"], s["task_name"], s["video_file"])] = {
            "score": float(s["score"]),
            "task_name": s["task_name"],
            "split": s["split"],
        }
    n_samples = len(data["samples"])
    if len(out) != n_samples:
        raise ValueError(
            f"{arm}: {n_samples} samples collapsed to {len(out)} unique keys — the clip key "
            f"is not unique. Refusing to report a paired test on deduplicated data."
        )
    logger.info("%s: %d scored clips", arm, len(out))
    return out


def _cluster_bootstrap(
    by_family: dict[str, list[tuple[float, float]]], rng: random.Random
) -> tuple[list[float], list[float]]:
    """Bootstrap the paired and unpaired mean differences by resampling FAMILIES.

    Args:
        by_family: ``{task_name: [(score_a, score_b), ...]}``.
        rng: Seeded RNG.

    Returns:
        ``(paired_deltas, unpaired_deltas)``, one entry per replicate.
    """
    families = list(by_family)
    n_fam = len(families)
    paired: list[float] = []
    unpaired: list[float] = []
    for _ in range(N_BOOTSTRAP):
        picked = [families[rng.randrange(n_fam)] for _ in range(n_fam)]
        a_vals: list[float] = []
        b_vals: list[float] = []
        d_vals: list[float] = []
        for fam in picked:
            for sa, sb in by_family[fam]:
                a_vals.append(sa)
                b_vals.append(sb)
                d_vals.append(sa - sb)
        paired.append(sum(d_vals) / len(d_vals))
        # The UNPAIRED comparator: resample the two arms' families INDEPENDENTLY, which is
        # what differencing two separately-reported aggregates implicitly assumes.
        picked_b = [families[rng.randrange(n_fam)] for _ in range(n_fam)]
        b_indep = [sb for fam in picked_b for _, sb in by_family[fam]]
        unpaired.append(sum(a_vals) / len(a_vals) - sum(b_indep) / len(b_indep))
    return paired, unpaired


def _stdev(xs: list[float]) -> float:
    """Population standard deviation of a bootstrap sample."""
    if len(xs) < 2:
        return 0.0
    mean = sum(xs) / len(xs)
    return (sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def _percentile(sorted_xs: list[float], q: float) -> float:
    """Linear-interpolated percentile of an already-sorted list."""
    if not sorted_xs:
        return 0.0
    idx = q * (len(sorted_xs) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (idx - lo)


def analyse_split(name: str, rows: list[tuple[str, float, float]], seed: int = SEED) -> SplitResult:
    """Compute paired statistics for one set of clips.

    Args:
        name: Split label for the report.
        rows: ``[(task_name, score_a, score_b), ...]``.
        seed: RNG seed for the cluster bootstrap.

    Returns:
        The populated :class:`SplitResult`.
    """
    by_family: dict[str, list[tuple[float, float]]] = {}
    for fam, sa, sb in rows:
        by_family.setdefault(fam, []).append((sa, sb))
    mean_a = sum(sa for _, sa, _ in rows) / len(rows)
    mean_b = sum(sb for _, _, sb in rows) / len(rows)
    delta = mean_a - mean_b

    rng = random.Random(seed)
    paired, unpaired = _cluster_bootstrap(by_family, rng)
    paired_sorted = sorted(paired)
    se_paired = _stdev(paired)
    se_unpaired = _stdev(unpaired)
    # Two-sided bootstrap p: how often a replicate lands on the other side of zero.
    # NOTE the explicit branch — an `or` chain here is a real bug, because a genuinely
    # ZERO opposite-sign count (a maximally significant result) is falsy and would fall
    # through to the other branch, reporting p≈1.0 for the strongest possible evidence.
    if delta > 0:
        n_opposite = sum(1 for d in paired if d <= 0.0)
    else:
        n_opposite = sum(1 for d in paired if d >= 0.0)
    p_two = min(1.0, 2.0 * n_opposite / len(paired))
    ci_low, ci_high = _percentile(paired_sorted, 0.025), _percentile(paired_sorted, 0.975)
    return SplitResult(
        name=name,
        n_clips=len(rows),
        n_families=len(by_family),
        mean_a=mean_a,
        mean_b=mean_b,
        delta=delta,
        se_paired=se_paired,
        ci_low=ci_low,
        ci_high=ci_high,
        se_unpaired=se_unpaired,
        se_ratio=(se_unpaired / se_paired) if se_paired else 0.0,
        p_two_sided=p_two,
        significant=not (ci_low <= 0.0 <= ci_high),
    )


def compare(
    root: Path, arm_a: str, arm_b: str, label_a: str, label_b: str, seed: int = SEED
) -> PairedReport:
    """Run the full paired comparison of two arms.

    Args:
        root: EvalKit ``evaluation_results`` directory.
        arm_a: Arm A sub-directory.
        arm_b: Arm B sub-directory.
        label_a: Verified provenance string for arm A.
        label_b: Verified provenance string for arm B.
        seed: RNG seed.

    Returns:
        The populated :class:`PairedReport`.

    Raises:
        ValueError: The two arms share no clips.
    """
    a, b = load_arm(root, arm_a), load_arm(root, arm_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError(f"{arm_a} and {arm_b} share no clips — check the arm names")
    only_a, only_b = len(set(a) - set(b)), len(set(b) - set(a))
    if only_a or only_b:
        logger.warning("unpaired clips dropped: only in A=%d, only in B=%d", only_a, only_b)

    pooled = [(a[k]["task_name"], a[k]["score"], b[k]["score"]) for k in shared]
    report = PairedReport(
        arm_a=arm_a, arm_b=arm_b, label_a=label_a, label_b=label_b, n_only_a=only_a, n_only_b=only_b
    )
    for split in (SPLIT_ID, SPLIT_OOD):
        rows = [
            (a[k]["task_name"], a[k]["score"], b[k]["score"])
            for k in shared
            if a[k]["split"] == split
        ]
        if rows:
            report.splits.append(analyse_split(split, rows, seed))
    overall = analyse_split("Overall", pooled, seed)
    report.splits.append(overall)
    report.min_detectable_effect = 2.0 * overall.se_paired
    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, required=True, help="EvalKit evaluation_results dir")
    p.add_argument("--arm-a", required=True, help="arm A sub-directory (the new arm)")
    p.add_argument("--arm-b", required=True, help="arm B sub-directory (the comparator)")
    p.add_argument("--label-a", default="", help="verified provenance of arm A (planner, regime)")
    p.add_argument("--label-b", default="", help="verified provenance of arm B")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=None, help="write the report JSON here")
    return p.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    report = compare(args.root, args.arm_a, args.arm_b, args.label_a, args.label_b, args.seed)
    print(f"\n{'=' * 78}")
    print(f"PAIRED: {args.arm_a}  MINUS  {args.arm_b}")
    if args.label_a or args.label_b:
        print(f"  A = {args.label_a}\n  B = {args.label_b}")
    print(f"{'=' * 78}")
    print(
        f"{'split':<14}{'n':>5}{'fam':>5}{'mean_A':>9}{'mean_B':>9}"
        f"{'delta':>9}{'SE':>8}{'95% CI':>18}{'sig':>5}"
    )
    for s in report.splits:
        ci = f"[{s.ci_low:+.4f},{s.ci_high:+.4f}]"
        print(
            f"{s.name:<14}{s.n_clips:>5}{s.n_families:>5}{s.mean_a:>9.4f}{s.mean_b:>9.4f}"
            f"{s.delta:>+9.4f}{s.se_paired:>8.4f}{ci:>18}{'YES' if s.significant else 'no':>5}"
        )
    ov = report.splits[-1]
    print(f"\nPAIRED SE (Overall)      : {ov.se_paired:.4f}")
    print(
        f"UNPAIRED SE (what we quoted): {ov.se_unpaired:.4f}   -> pairing buys {ov.se_ratio:.2f}x"
    )
    print(f"MIN DETECTABLE EFFECT (~2*SE): {report.min_detectable_effect:.4f}")
    print("  BindWeave's whole MLLM contribution is ~0.0245 on this scale.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report.to_dict(), indent=2))
        logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
