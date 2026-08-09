#!/usr/bin/env python
"""Compare two VBVR-EvalKit runs clip-by-clip and apply the oracle-ceiling decision rule.

Why paired. Both runs score the SAME 500 bench clips with the same seed and the same first
frames; only the prompt differs. Comparing two *means* throws that away and leaves an
unpaired SE of about 0.018 (per-clip sd ~0.4 over 500), so a real +0.03 effect would look
like noise. Pairing per clip cancels the clip-difficulty variance — which dominates here,
since family means span 0.001 to 0.972 — and typically shrinks the SE several-fold.

The decision rule is fixed BEFORE the numbers land (see docs/): measured against the plain
LoRA baseline of 0.5704,
    delta >= +0.05  -> the plan matters; run the shuffled-plan control, then the VLM arm
    +0.02..+0.05    -> weak; the shuffled control is mandatory (could be "longer prompt"
                       rather than "correct prompt")
    delta <= +0.02  -> a PERFECT plan does not move the DiT, so no VLM improvement can
                       ->pivot to VideoRLVR SDE-GRPO on the DiT
ID and OOD are always reported separately: every prior conditioning arm was crushed
specifically on OOD, so an ID-only gain does not pass.

Usage:
    python compare_vbvr_runs.py --baseline <base_results.json> --arm <arm_results.json> \\
        [--label-baseline plain] [--label-arm oracle]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

SPLITS = ("In_Domain", "Out_of_Domain", "overall")


def sample_key(s: dict[str, Any]) -> str:
    """Stable per-clip key: ``split/task/file``, independent of the run's output root."""
    parts = Path(s["video_path"]).parts
    return "/".join(parts[-3:])


def load_run(path: Path) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Load an EvalKit results JSON.

    Args:
        path: ``<run>_vbvr_results.json``.

    Returns:
        ``(per_clip_score, summary)`` where ``per_clip_score`` maps ``split/task/file`` to
        the clip's score and ``summary`` is EvalKit's own summary block.
    """
    d = json.loads(Path(path).read_text())
    per_clip = {sample_key(s): float(s["score"]) for s in d["samples"] if "score" in s}
    return per_clip, d.get("summary", {})


def family_of(key: str) -> str:
    """Generator/task family for a clip key ``split/task/file``.

    Args:
        key: A clip key produced by :func:`sample_key`.

    Returns:
        The task component, which is the cluster unit for the standard error.
    """
    parts = key.split("/")
    return parts[1] if len(parts) >= 2 else key


def paired_stats(deltas: list[float], families: list[str] | None = None) -> dict[str, float]:
    """Mean, standard error and t for paired per-clip deltas, clustered by family.

    VBVR-Bench ships 5 clips per generator family, and those 5 share a generator, a task and
    a difficulty — they are NOT 500 independent observations. Treating them as independent
    understates the standard error: measured on the oracle-vs-plain comparison the per-clip
    deltas have ICC 0.38, so the iid SE is too small by a factor of 1.59 (t 6.02 -> 3.78).
    Every "significant" result on this bench is inflated by roughly that much unless the
    clustering is handled, so the CLUSTER-ROBUST numbers are the ones reported.

    When ``families`` is given, ``se``/``t``/``ci95`` are the CR1 cluster-robust values with
    G-1 degrees of freedom; the iid values are still returned under ``se_iid``/``t_iid`` so
    the inflation is visible rather than silently swapped. When it is omitted the behaviour
    is the plain iid paired t (kept for callers that genuinely have independent units).

    Args:
        deltas: Per-clip (arm - baseline) score differences.
        families: Cluster label per delta, same order and length. None = iid.

    Returns:
        Dict with ``n``, ``mean``, ``sd``, ``se``, ``t``, ``ci95``, ``se_iid``, ``t_iid``,
        ``n_clusters``, ``icc``, ``inflation``.
    """
    n = len(deltas)
    base = {
        "n": n,
        "mean": 0.0,
        "sd": 0.0,
        "se": 0.0,
        "t": 0.0,
        "ci95": 0.0,
        "se_iid": 0.0,
        "t_iid": 0.0,
        "n_clusters": 0,
        "icc": 0.0,
        "inflation": 1.0,
    }
    if n == 0:
        return base
    mean = sum(deltas) / n
    base["mean"] = mean
    if n == 1:
        return base
    var = sum((d - mean) ** 2 for d in deltas) / (n - 1)
    sd = math.sqrt(var)
    se_iid = sd / math.sqrt(n)
    base.update(
        {
            "sd": sd,
            "se": se_iid,
            "se_iid": se_iid,
            "t": (mean / se_iid) if se_iid else 0.0,
            "t_iid": (mean / se_iid) if se_iid else 0.0,
            "ci95": 1.96 * se_iid,
        }
    )
    if not families or len(families) != n:
        return base

    by_fam: dict[str, list[float]] = {}
    for fam, d in zip(families, deltas, strict=True):
        by_fam.setdefault(fam, []).append(d)
    g = len(by_fam)
    if g < 2:
        return base

    # CR1 cluster-robust SE: sum of squared within-cluster residual sums, with the usual
    # G/(G-1) small-cluster correction.
    ssq = sum(sum(v - mean for v in vs) ** 2 for vs in by_fam.values())
    se_cr = math.sqrt(ssq * g / (g - 1)) / n

    # ICC, reported so the inflation is auditable rather than a magic constant.
    m = n / g
    msb = sum(len(vs) * (sum(vs) / len(vs) - mean) ** 2 for vs in by_fam.values()) / (g - 1)
    msw = sum(sum((v - sum(vs) / len(vs)) ** 2 for v in vs) for vs in by_fam.values()) / (n - g)
    denom = msb + (m - 1) * msw
    icc = ((msb - msw) / denom) if denom else 0.0

    # t critical value at G-1 df. Table beats a scipy dependency; the suite stays dep-free.
    tcrit = _t_crit_95(g - 1)
    base.update(
        {
            "se": se_cr,
            "t": (mean / se_cr) if se_cr else 0.0,
            "ci95": tcrit * se_cr,
            "n_clusters": g,
            "icc": icc,
            "inflation": (se_cr / se_iid) if se_iid else 1.0,
        }
    )
    return base


def _t_crit_95(df: int) -> float:
    """Two-sided 95% t critical value, via a small table with linear interpolation.

    Args:
        df: Degrees of freedom (clusters - 1).

    Returns:
        The critical value; 1.96 asymptotically.
    """
    table = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        10: 2.228,
        15: 2.131,
        20: 2.086,
        25: 2.060,
        30: 2.042,
        40: 2.021,
        50: 2.009,
        60: 2.000,
        80: 1.990,
        100: 1.984,
        200: 1.972,
    }
    if df <= 0:
        return float("inf")
    if df in table:
        return table[df]
    keys = sorted(table)
    if df > keys[-1]:
        return 1.96
    lo = max(k for k in keys if k < df)
    hi = min(k for k in keys if k > df)
    frac = (df - lo) / (hi - lo)
    return table[lo] + frac * (table[hi] - table[lo])


def split_of(key: str) -> str:
    """Map a clip key to its EvalKit split name."""
    return "In_Domain" if key.startswith("In-Domain") else "Out_of_Domain"


def verdict(delta: float) -> str:
    """Apply the pre-registered decision rule to an Overall delta.

    The rule was authored for the ORACLE-vs-plain ceiling comparison, where "delta <= +0.02"
    means a *perfect* plan fails to move the DiT and the thesis dies. Applying the same
    thresholds to any other arm keeps the bands but NOT that interpretation: a null for the
    blind arm means a *realistic* plan does not help, which is a claim about the VLM, not
    about the DiT. The strings below are therefore stated in terms of the arm under test, so
    the output cannot be misread when the rule is applied to a non-oracle comparison.

    Args:
        delta: Overall paired delta (arm - baseline).

    Returns:
        The band label for this delta.
    """
    if delta >= 0.05:
        return "PLAN MATTERS for the arm under test (oracle-rule band: build the VLM arm)"
    if delta > 0.02:
        return "WEAK - shuffled-plan control MANDATORY (may be prompt length, not content)"
    return "NULL - this arm's plan does not move the DiT (for ORACLE only: thesis dead)"


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--arm", required=True, type=Path)
    p.add_argument("--label-baseline", default="baseline")
    p.add_argument("--label-arm", default="arm")
    p.add_argument("--top-movers", type=int, default=8)
    p.add_argument(
        "--apply-decision-rule",
        action="store_true",
        help="Print the oracle-ceiling verdict. OFF by default: the rule is specific to "
        "oracle-plan-vs-plain on the SAME checkpoint, and printing 'THESIS DEAD' under any "
        "other comparison (e.g. full-FT vs LoRA) is actively misleading.",
    )
    return p.parse_args()


def main() -> None:
    """Print the paired comparison and the decision-rule verdict."""
    args = parse_args()
    base, base_sum = load_run(args.baseline)
    arm, arm_sum = load_run(args.arm)

    shared = sorted(set(base) & set(arm))
    if not shared:
        raise SystemExit("no overlapping clips between the two runs")
    only_b, only_a = len(set(base) - set(arm)), len(set(arm) - set(base))
    if only_b or only_a:
        logger.warning(
            "UNPAIRED CLIPS: %d only in %s, %d only in %s (excluded from the paired test)",
            only_b,
            args.label_baseline,
            only_a,
            args.label_arm,
        )

    logger.info("paired on %d clips (%s vs %s)\n", len(shared), args.label_baseline, args.label_arm)

    # EvalKit's own headline numbers, for cross-checking against the .results.log
    logger.info("%-16s %10s %10s %10s", "split", args.label_baseline, args.label_arm, "delta")
    logger.info("%s", "-" * 50)
    for sp in SPLITS:
        b = base_sum.get(sp, {}).get("mean_score")
        a = arm_sum.get(sp, {}).get("mean_score")
        if b is None or a is None:
            continue
        logger.info("%-16s %10.4f %10.4f %+10.4f", sp, b, a, a - b)

    logger.info("\npaired per-clip deltas")
    logger.info("%s", "-" * 72)
    logger.info(
        "%-16s %6s %5s %9s %9s %9s %8s %8s",
        "split",
        "n",
        "fams",
        "mean",
        "se(clus)",
        "95% CI",
        "t",
        "t_iid",
    )
    groups: dict[str, list[float]] = {"In_Domain": [], "Out_of_Domain": [], "overall": []}
    fams: dict[str, list[str]] = {"In_Domain": [], "Out_of_Domain": [], "overall": []}
    for k in shared:
        d = arm[k] - base[k]
        sp = split_of(k)
        groups[sp].append(d)
        fams[sp].append(family_of(k))
        groups["overall"].append(d)
        fams["overall"].append(family_of(k))
    for sp in SPLITS:
        st = paired_stats(groups[sp], fams[sp])
        logger.info(
            "%-16s %6d %5d %+9.4f %9.4f %9s %8.2f %8.2f",
            sp,
            st["n"],
            st["n_clusters"],
            st["mean"],
            st["se"],
            f"+-{st['ci95']:.4f}",
            st["t"],
            st["t_iid"],
        )

    # Per-category, from EvalKit's own breakdown (categories are not on the sample records).
    bc = base_sum.get("overall", {}).get("by_category", {})
    ac = arm_sum.get("overall", {}).get("by_category", {})
    cats = sorted(set(bc) & set(ac))
    if cats:
        logger.info("\nby category (EvalKit breakdown)")
        logger.info("%s", "-" * 50)
        for c in sorted(cats, key=lambda c: _mean(ac[c]) - _mean(bc[c])):
            logger.info(
                "%-16s %10.4f %10.4f %+10.4f",
                c,
                _mean(bc[c]),
                _mean(ac[c]),
                _mean(ac[c]) - _mean(bc[c]),
            )

    movers = sorted(((arm[k] - base[k], k) for k in shared), key=lambda t: t[0])
    logger.info("\nlargest regressions")
    for d, k in movers[: args.top_movers]:
        logger.info("  %+.3f  %s", d, k)
    logger.info("largest gains")
    for d, k in reversed(movers[-args.top_movers :]):
        logger.info("  %+.3f  %s", d, k)

    st = paired_stats(groups["overall"], fams["overall"])
    n_better = sum(1 for d in groups["overall"] if d > 0)
    n_worse = sum(1 for d in groups["overall"] if d < 0)
    logger.info(
        "\nclips improved: %d  worsened: %d  unchanged: %d",
        n_better,
        n_worse,
        len(groups["overall"]) - n_better - n_worse,
    )
    logger.info("\n%s", "=" * 72)
    logger.info(
        "Overall paired delta = %+.4f (95%% CI +-%.4f, t=%.2f) "
        "[family-clustered, %d families, ICC %.3f, SE x%.2f vs iid t=%.2f]",
        st["mean"],
        st["ci95"],
        st["t"],
        st["n_clusters"],
        st["icc"],
        st["inflation"],
        st["t_iid"],
    )
    lo = st["mean"] - st["ci95"]
    hi = st["mean"] + st["ci95"]
    logger.info("CI spans [%+.4f, %+.4f]", lo, hi)
    if args.apply_decision_rule:
        # Calibration note (measured, not assumed): full-FT-vs-LoRA on these same 500 clips
        # gives a paired 95% CI of +-0.0234. The rule's "<= +0.02 is dead" boundary
        # therefore sits right at the noise floor, +0.05 is ~4 SE, and the +0.02..+0.05
        # band is the genuinely ambiguous zone the shuffled-plan control exists to resolve.
        logger.info("VERDICT (point estimate): %s", verdict(st["mean"]))
        # The point estimate alone overstates confidence when the CI straddles a threshold.
        # Report the verdict at both ends of the family-clustered interval; when they differ
        # the honest reading is "consistent with either", not the point estimate's label.
        v_lo, v_hi = verdict(lo), verdict(hi)
        if v_lo != v_hi:
            logger.info(
                "VERDICT (95%% CI): AMBIGUOUS - interval spans two bands\n"
                "    lower %+.4f -> %s\n    upper %+.4f -> %s",
                lo,
                v_lo,
                hi,
                v_hi,
            )
        else:
            logger.info("VERDICT (95%% CI): %s at both ends - robust", v_lo)
    logger.info("%s", "=" * 72)


def _mean(v: Any) -> float:
    """Category entries are either a scalar mean or a list of scores."""
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        for k in ("mean_score", "mean"):
            if k in v:
                return float(v[k])
        v = v.get("scores", [])
    return (sum(v) / len(v)) if v else 0.0


if __name__ == "__main__":
    main()
