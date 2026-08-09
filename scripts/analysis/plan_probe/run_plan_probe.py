#!/usr/bin/env python
"""Phase-1 presence probe: PF-0 calibration, then Tests A, B and C.

Phase 1 asks only whether future-state information is **present** in the blind VLM's hidden
states. It involves no Wan and can conclude nothing about whether Wan could use that
information — see ``docs/hidden-state-probe-prereg.md`` §0.

Order is not negotiable:

1. **PF-0 ceiling calibration.** Fit the readout to a *known-perfect* source (an encoder
   embedding of the true final frame) and pick the rank/centering that detects it. If even
   a perfect source cannot clear ``GATE_A_SIGMA``, the instrument is blind and the run
   **stops** — this is precisely the gate whose absence made the three previous probes
   uninterpretable.
2. **Test A** — oracle → future. A gate: if the oracle's states carry nothing decodable,
   no blind result means anything.
3. **Test B** — blind → future (absolute presence) and **Test C** — blind → oracle
   (relative presence). These imply *different* Phase-2 objectives and are kept separate.

Every statistic is reported standardised against its own within-family permutation null,
because the measured null for this design does not sit at zero.

Usage:
    python run_plan_probe.py --features FEATURES.npz --out RESULTS.json [--n-perm 5000]
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from think_gen import planprobe as C
from think_gen.planprobe import fwl, pls, stats
from think_gen.planprobe.folds import (
    iter_splits,
    within_family_derangement,
    within_family_permutations,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Target dimensions kept after rotating onto the training row space. Cosine is invariant
# under an orthonormal rotation, so keeping the FULL row space (rank <= n_train) is exact and
# changes no number. A smaller value would be faster but measurably alters the statistic
# (corr 0.836 at 128), so precision is traded via the permutation count instead — the target
# definition stays exactly as preregistered.
Y_SUBSPACE_DIM = None


@dataclass
class TestResult:
    """Outcome of one source → target test.

    Attributes:
        name: Test id.
        s_raw: Mean per-clip cosine between prediction and truth.
        s_hat: ``s_raw`` minus the permutation-null mean. The reportable effect.
        z: ``s_hat`` in null standard deviations.
        p: One-sided permutation p-value.
        sigma: Null standard deviation.
        n: Clips scored.
        n_families: Clusters.
        retrieval: Within-family top-1 and its chance level, when computed.
        extra: Anything else worth recording.
    """

    name: str
    s_raw: float
    s_hat: float
    z: float
    p: float
    sigma: float
    n: int
    n_families: int
    retrieval: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the results JSON."""
        return asdict(self)


def _row_cosine(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-row cosine similarity.

    Args:
        pred: ``[n, q]`` predictions.
        truth: ``[n, q]`` targets.

    Returns:
        ``[n]`` cosines.
    """
    num = (pred * truth).sum(1)
    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(truth, axis=1) + 1e-12
    return num / den


def prepare_x_folds(
    x: np.ndarray,
    b: np.ndarray,
    families: list[str],
    alphas: list[float],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute the permutation-INVARIANT X-side work, once.

    Permuting the target changes Y and nothing else. With ``alpha`` fixed per fold, the X
    residualization and its row-space reduction are therefore identical across every
    permutation draw — but recomputing them per draw meant an SVD of a [400, 4096] matrix
    5000 times per test. Measured on real data that put the run on a ~3.5-DAY trajectory
    (1h45 per PF-0 cell). Hoisting it is a pure speedup: the arithmetic per draw is unchanged.

    Args:
        x: ``[n, p]`` source features.
        b: ``[n, r]`` nuisance features.
        families: Family label per row.
        alphas: One ridge alpha per outer fold.

    Returns:
        Per fold: ``(train_idx, test_idx, x_train_reduced, x_test_reduced)``, already
        residualized on B, centered, and projected onto the training row space.
    """
    out = []
    for fold_i, (tr, te) in enumerate(iter_splits(families, k=C.OUTER_K, seed=0)):
        a = alphas[fold_i]
        x_tr, x_te, _ = fwl.crossfit_residualize(x, b, tr, te, a)
        xm = x_tr.mean(0, keepdims=True)
        xtr_r, xte_r = pls.rowspace_reduce(x_tr - xm, x_te - xm)
        out.append((tr, te, xtr_r, xte_r))
    return out


def cv_cosines_fast(
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    b: np.ndarray,
    families: list[str],
    rank: int,
    center: str,
    alphas: list[float],
) -> np.ndarray:
    """Per-clip cosines using precomputed X folds. Identical maths to :func:`cv_cosines`.

    Args:
        prepared: Output of :func:`prepare_x_folds`.
        y: ``[n, q]`` target (permuted or observed).
        b: ``[n, r]`` nuisance features.
        families: Family label per row.
        rank: PLS rank.
        center: Target centering.
        alphas: Per-fold ridge alphas.

    Returns:
        ``[n]`` per-clip cosines in original row order.
    """
    y = y.astype(np.float64)
    if center == "family_mean":
        y = y.copy()
        for f in set(families):
            idx = [i for i, ff in enumerate(families) if ff == f]
            y[idx] -= y[idx].mean(0, keepdims=True)

    out = np.zeros(len(families), dtype=float)
    for fold_i, (tr, te, xtr_r, xte_r) in enumerate(prepared):
        y_tr, y_te, _ = fwl.crossfit_residualize(y, b, tr, te, alphas[fold_i])
        ym = y_tr.mean(0, keepdims=True)
        ytr_c = y_tr - ym
        # TARGET-SUBSPACE REDUCTION. Rotate the target onto an orthonormal basis of its own
        # training row space, truncated to Y_SUBSPACE_DIM. Cosine is invariant under an
        # orthonormal rotation, so the row-space part is EXACT; the truncation is the one
        # approximation, and it is nearly free because a rank-k PLS prediction already lives
        # in a k-dimensional subspace of the target (k <= 64 here), so components beyond that
        # cannot be expressed by the readout anyway. Applied identically to the observed and
        # permuted targets, so the null remains the correct reference.
        _, sv, vt = pls.svd_safe(ytr_c)
        keep = int(np.sum(sv > sv[0] * 1e-10)) if sv.size else 0
        if Y_SUBSPACE_DIM is not None:
            keep = min(keep, Y_SUBSPACE_DIM)
        v = vt[:keep].T
        # Fit PLS in the rotated space, then rotate the prediction BACK and add the training
        # mean, so the cosine is taken in the original target space against the original
        # y_test — bit-identical to cv_cosines. Comparing inside the rotated space instead
        # silently drops the mean component and shifts every value (measured 1.1e-01).
        coef = pls.pls2(xtr_r, ytr_c @ v, rank)
        pred = (xte_r @ coef) @ v.T + ym
        out[te] = _row_cosine(pred, y_te)
    return out


def cv_cosines(
    x: np.ndarray,
    y: np.ndarray,
    b: np.ndarray,
    families: list[str],
    rank: int,
    center: str,
    alpha: float | None = None,
) -> np.ndarray:
    """Cross-family CV predictions, residualized on B inside each fold.

    Args:
        x: ``[n, p]`` source features.
        y: ``[n, q]`` target.
        b: ``[n, r]`` nuisance features (first frame + task).
        families: Family label per row.
        rank: PLS rank.
        center: ``"raw"`` or ``"family_mean"`` target centering.
        alpha: Ridge penalty; selected per fold when None.

    Returns:
        ``[n]`` per-clip cosines in original row order.
    """
    y = y.astype(np.float64)
    if center == "family_mean":
        # Remove each family's mean target. The within-family null discards between-family
        # structure anyway, so leaving it in just spends low-rank capacity on noise.
        y = y.copy()
        for f in set(families):
            idx = [i for i, ff in enumerate(families) if ff == f]
            y[idx] -= y[idx].mean(0, keepdims=True)

    out = np.zeros(len(families), dtype=float)
    for fold_i, (tr, te) in enumerate(iter_splits(families, k=C.OUTER_K, seed=0)):
        if alpha is not None:
            a = alpha[fold_i] if isinstance(alpha, (list, tuple, np.ndarray)) else alpha
        else:
            a = fwl.pick_alpha(b[tr], y[tr], [families[i] for i in tr])
        x_tr, x_te, _ = fwl.crossfit_residualize(x, b, tr, te, a)
        y_tr, y_te, _ = fwl.crossfit_residualize(y, b, tr, te, a)
        pred = pls.fit_predict(x_tr, y_tr, x_te, rank)
        out[te] = _row_cosine(pred, y_te)
    return out


def fold_alphas(y: np.ndarray, b: np.ndarray, families: list[str], center: str) -> list[float]:
    """Select one ridge alpha per fold from the OBSERVED data, for reuse under permutation.

    Re-selecting alpha inside every permutation is both ~17x more expensive and subtly
    wrong: it lets the nuisance model's flexibility differ between the null and the observed
    statistic, so the two are no longer the same estimator. Fixing alpha per fold — chosen
    on observed rows, inside the training fold — keeps the readout identical across all
    5000 draws, which is what makes the permutation null a valid reference.

    Args:
        y: Target.
        b: Nuisance features.
        families: Family label per row.
        center: Target centering, applied before selection so alpha matches the used target.

    Returns:
        One alpha per outer fold.
    """
    yy = y.astype(np.float64)
    if center == "family_mean":
        yy = yy.copy()
        for f in set(families):
            idx = [i for i, ff in enumerate(families) if ff == f]
            yy[idx] -= yy[idx].mean(0, keepdims=True)
    return [
        fwl.pick_alpha(b[tr], yy[tr], [families[i] for i in tr])
        for tr, _ in iter_splits(families, k=C.OUTER_K, seed=0)
    ]


def run_test(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    b: np.ndarray,
    families: list[str],
    rank: int,
    center: str,
    n_perm: int,
    seed: int = 0,
) -> TestResult:
    """Run one source → target test against a within-family permutation null.

    Args:
        name: Test id.
        x: Source features.
        y: Target.
        b: Nuisance features.
        families: Family label per row.
        rank: PLS rank.
        center: Target centering.
        n_perm: Permutation draws.
        seed: Permutation seed.

    Returns:
        The populated :class:`TestResult`.
    """
    alphas = fold_alphas(y, b, families, center)
    prepared = prepare_x_folds(x, b, families, alphas)
    obs = cv_cosines_fast(prepared, y, b, families, rank, center, alphas)
    s_raw = float(obs.mean())
    table = within_family_permutations(families, n_perm=n_perm, seed=seed)
    null = np.empty(len(table))
    for i, perm in enumerate(table):
        null[i] = float(
            cv_cosines_fast(prepared, y[perm], b, families, rank, center, alphas).mean()
        )
    s_hat, z = stats.standardize(s_raw, null)
    return TestResult(
        name=name,
        s_raw=s_raw,
        s_hat=s_hat,
        z=z,
        p=stats.p_one_sided(s_raw, null),
        sigma=float(null.std(ddof=1)),
        n=len(families),
        n_families=len(set(families)),
    )


def pf0_calibrate(
    perfect: np.ndarray,
    y: np.ndarray,
    b: np.ndarray,
    families: list[str],
    n_perm: int,
) -> dict[str, Any]:
    """Select rank and centering against a KNOWN-PERFECT source, before touching arm data.

    The original spec fixed rank at 8. Measured, that cannot detect a perfect source — the
    residual is dominated by between-family variance, which low-rank PLS spends capacity on
    and the within-family null then discards. Selecting here, on a source that contains the
    answer by construction, uses no arm data and so cannot bias the arm results.

    Args:
        perfect: ``[n, q]`` embedding of the true final frame.
        y: ``[n, q]`` target.
        b: ``[n, r]`` nuisance features.
        families: Family label per row.
        n_perm: Permutation draws (a reduced count is fine here).

    Returns:
        Dict with the selected ``rank``/``centering``, the full lattice and ``passed``.
    """
    lattice = []
    for center in C.TARGET_CENTERING_LATTICE:
        for rank in C.PLS_RANK_LATTICE:
            r = run_test(
                f"pf0::{center}::rank{rank}", perfect, y, b, families, rank, center, n_perm
            )
            lattice.append({"centering": center, "rank": rank, **r.to_dict()})
            logger.info("  PF-0 %-12s rank=%-3d s_hat=%+.4f z=%+.2f", center, rank, r.s_hat, r.z)
    best = max(lattice, key=lambda d: d["z"])
    return {
        "lattice": lattice,
        "rank": best["rank"],
        "centering": best["centering"],
        "z": best["z"],
        "passed": bool(best["z"] >= C.GATE_A_SIGMA),
        "gate_sigma": C.GATE_A_SIGMA,
    }


def main() -> None:
    """Run PF-0, then Tests A/B/C, and write the results JSON."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, required=True, help="npz from build_features.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-perm", type=int, default=C.N_PERM_PRIMARY)
    ap.add_argument("--n-perm-pf0", type=int, default=500)
    ap.add_argument("--force-rank", type=int, default=0, help="skip PF-0 selection (testing only)")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    families = [str(f) for f in d["families"]]
    b, y = d["B"], d["Y"]
    x_blind, x_oracle = d["X_blind"], d["X_oracle"]
    perfect = d["PERFECT"]

    results: dict[str, Any] = {"n_clips": len(families), "n_families": len(set(families))}

    logger.info("=== PF-0 ceiling calibration (known-perfect source) ===")
    pf0 = pf0_calibrate(perfect, y, b, families, args.n_perm_pf0)
    results["pf0"] = pf0
    rank = args.force_rank or pf0["rank"]
    center = pf0["centering"]
    logger.info("PF-0 selected rank=%d centering=%s (z=%.2f)", rank, center, pf0["z"])

    if not pf0["passed"] and not args.force_rank:
        logger.info(
            "\nSTOP: a PERFECT source reaches only z=%.2f < %.1f. The instrument cannot "
            "detect the effect it is built to detect, so NO arm result would be "
            "interpretable. Fix the target or the representation before spending more GPU.",
            pf0["z"],
            C.GATE_A_SIGMA,
        )
        args.out.write_text(json.dumps({**results, "verdict": "PF0_FAILED"}, indent=2))
        raise SystemExit(2)

    logger.info("\n=== Test A: oracle -> future (GATE) ===")
    a = run_test("A_oracle_future", x_oracle, y, b, families, rank, center, args.n_perm)
    results["test_A"] = a.to_dict()
    logger.info("  s_hat=%+.4f z=%+.2f p=%.4f", a.s_hat, a.z, a.p)

    logger.info("\n=== Test B: blind -> future ===")
    bt = run_test("B_blind_future", x_blind, y, b, families, rank, center, args.n_perm)
    results["test_B"] = bt.to_dict()
    logger.info("  s_hat=%+.4f z=%+.2f p=%.4f", bt.s_hat, bt.z, bt.p)

    logger.info("\n=== Test C: blind -> oracle latent ===")
    ct = run_test("C_blind_oracle", x_blind, x_oracle, b, families, rank, center, args.n_perm)
    results["test_C"] = ct.to_dict()
    logger.info("  s_hat=%+.4f z=%+.2f p=%.4f", ct.s_hat, ct.z, ct.p)

    # SHAM control for Test C. blind and oracle share a task prompt and a first frame, so a
    # blind->oracle match can come from shared structure with zero future information — the
    # red team measured within-family top-1 at 0.676 from the prompt alone (chance 0.200).
    # Scoring blind against a SIBLING's oracle representation isolates that shared component.
    # Free: a within-family derangement of the oracle rows, no extra extraction.
    logger.info("\n=== Test C-SHAM: blind -> a SIBLING's oracle latent ===")
    derange = within_family_derangement(families, seed=11)
    n_fixed = int(np.sum(derange == np.arange(len(families))))
    cs = run_test(
        "C_sham", x_blind, x_oracle[derange], b, families, rank, center, args.n_perm, seed=11
    )
    results["test_C_sham"] = {**cs.to_dict(), "n_unpaired_families": n_fixed}
    logger.info("  s_hat=%+.4f z=%+.2f (fixed points: %d)", cs.s_hat, cs.z, n_fixed)
    c_gap = ct.s_hat - cs.s_hat
    c_survives = bool(ct.z >= 2.0 and c_gap > 0 and ct.s_hat > 2.0 * max(cs.s_hat, 0.0))
    results["test_C_sham_gap"] = {
        "gap": c_gap,
        "c_survives_sham": c_survives,
        "rule": "Test C counts as real only if z>=2 AND s_hat exceeds 2x the sham's s_hat",
    }
    logger.info(
        "  C - C_sham = %+.4f -> Test C %s",
        c_gap,
        "SURVIVES the sham" if c_survives else "does NOT survive the sham",
    )

    a_pass = a.z >= C.GATE_A_SIGMA
    cert = stats.equivalence_certifiable(bt.s_hat, bt.sigma, a.s_hat, f=0.25)
    results["equivalence"] = cert
    # Test C is credited only if it beats its sham: otherwise the "signal" is shared
    # prompt/first-frame structure, not blind->oracle correspondence.
    z_c_effective = ct.z if c_survives else 0.0
    results["verdict"] = _verdict(a_pass, bt.z, z_c_effective, cert["certifiable"])

    logger.info("\n%s", "=" * 72)
    logger.info("VERDICT: %s", results["verdict"])
    if not a_pass:
        logger.info("Test A did not pass — nothing downstream is interpretable (cell C1).")
    elif bt.z < 2.0 and not cert["certifiable"]:
        logger.info(
            "Blind is not significant, but the null is NOT certifiable: the oracle reached "
            "%.1f sigma and %.1f is required at f=0.25. Report as 'not certifiable', "
            "never as 'no information'.",
            cert["oracle_sigma_achieved"],
            cert["required_oracle_sigma"],
        )
    logger.info("%s", "=" * 72)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    logger.info("results -> %s", args.out)


def _verdict(a_pass: bool, z_b: float, z_c: float, certifiable: bool) -> str:
    """Map the three test outcomes onto the preregistered decision cell.

    Args:
        a_pass: Whether Test A cleared the validity gate.
        z_b: Test B z.
        z_c: Test C z.
        certifiable: Whether a blind null is reportable as absence.

    Returns:
        The cell label and its Phase-2 action.
    """
    if not a_pass:
        return "C1 — instrument invalid; no decision"
    b_pos, c_pos = z_b >= 2.0, z_c >= 2.0
    if not b_pos and not c_pos:
        tail = "certified" if certifiable else "NOT certifiable"
        return f"C2 [VLM] — no blind future information ({tail}); do NOT enter Phase 2"
    if not b_pos and c_pos:
        return "C3 [PHASE2-DISTILL] — oracle-like semantics; Phase 2 with a distillation objective"
    if b_pos and not c_pos:
        return (
            "C4 [PHASE2-INTERFACE] — future info, not oracle-shaped; Phase 2 on direct prediction"
        )
    return (
        "C5 [PHASE2-INTERFACE + PHASE2-DISTILL] — future plan information present and oracle-like"
    )


if __name__ == "__main__":
    main()
