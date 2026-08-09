"""Permutation tests, family-clustered bootstrap, max-T correction and distance correlation.

Three commitments that shape every function here:

* **The family is the unit.** 100 families, not 500 clips. Bootstrap resamples families.
* **Raw scores are never reported alone.** The measured null for this design does not sit
  at zero (it sits around -0.045…-0.056), so a raw cosine is uninterpretable in isolation.
  Everything is reported standardised against its own permutation null as ``(s_hat, z, p)``.
* **A null needs a passing positive control.** Nothing here can establish absence on its
  own; :func:`equivalence_certifiable` encodes the condition under which "null" may even
  be said, and it depends on the oracle gate's effect size.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np


def p_one_sided(s_obs: float, s_null: np.ndarray) -> float:
    """One-sided permutation p-value with the ``+1`` correction.

    Args:
        s_obs: Observed statistic.
        s_null: Null draws.

    Returns:
        ``(1 + #{null >= obs}) / (1 + B)`` — never zero, which would overstate certainty.
    """
    b = len(s_null)
    return float((1 + int(np.sum(np.asarray(s_null) >= s_obs))) / (1 + b))


def standardize(s_obs: float, s_null: np.ndarray) -> tuple[float, float]:
    """Center the statistic on its null and express it in null standard deviations.

    Args:
        s_obs: Observed statistic.
        s_null: Null draws.

    Returns:
        ``(s_hat, z)`` where ``s_hat = s_obs - mean(null)``.
    """
    null = np.asarray(s_null, dtype=float)
    mu = float(null.mean()) if null.size else 0.0
    sd = float(null.std(ddof=1)) if null.size > 1 else 0.0
    s_hat = s_obs - mu
    return s_hat, (s_hat / sd if sd > 0 else 0.0)


def cluster_bootstrap(
    values: Sequence[float],
    families: Sequence[str],
    n_boot: int = 10000,
    seed: int = 0,
    shift: float = 0.0,
) -> dict[str, float]:
    """Bootstrap the mean by resampling FAMILIES, not clips.

    Args:
        values: Per-clip values.
        families: Family label per value.
        n_boot: Resample count.
        seed: RNG seed.
        shift: Value subtracted before summarising (for equivalence tests).

    Returns:
        Dict with ``mean``, ``lo``, ``hi`` (95%), ``se`` and ``n_families``.
    """
    v = np.asarray(values, dtype=float) - shift
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        by_fam[f].append(i)
    fams = sorted(by_fam)
    idx = [np.array(by_fam[f]) for f in fams]
    g = len(fams)
    if g == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "se": 0.0, "n_families": 0}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, g, size=g)
        draws[b] = float(
            np.concatenate([idx[j] for j in pick]).size
            and v[np.concatenate([idx[j] for j in pick])].mean()
        )
    return {
        "mean": float(v.mean()),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "se": float(draws.std(ddof=1)),
        "n_families": g,
    }


def paired_gap(
    values_a: Sequence[float],
    values_b: Sequence[float],
    families: Sequence[str],
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap the DIFFERENCE between two arms on the same clips.

    Bootstrapping each arm separately and comparing intervals is the wrong test — it
    ignores that both arms scored the same clips and badly overstates the uncertainty of
    the gap.

    Args:
        values_a: Per-clip values, arm A.
        values_b: Per-clip values, arm B.
        families: Family label per clip.
        n_boot: Resample count.
        seed: RNG seed.

    Returns:
        Bootstrap summary of ``a - b``.
    """
    d = np.asarray(values_a, dtype=float) - np.asarray(values_b, dtype=float)
    return cluster_bootstrap(d, families, n_boot=n_boot, seed=seed)


def within_family_retrieval(sim: np.ndarray, families: Sequence[str]) -> dict[str, float]:
    """Top-1 retrieval accuracy among same-family candidates. Chance = 0.20 at 5 clips.

    Args:
        sim: ``[n, n]`` similarity from each query to each candidate.
        families: Family label per row.

    Returns:
        Dict with ``top1``, ``chance``, ``n_queries``, ``mean_candidates``.
    """
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        by_fam[f].append(i)
    hits, total, cand = 0, 0, []
    for members in by_fam.values():
        if len(members) < 2:
            continue
        m = np.array(members)
        for q in m:
            scores = sim[q, m]
            if int(m[int(np.argmax(scores))]) == int(q):
                hits += 1
            total += 1
            cand.append(len(m))
    return {
        "top1": (hits / total) if total else 0.0,
        "chance": (1.0 / float(np.mean(cand))) if cand else 0.0,
        "n_queries": float(total),
        "mean_candidates": float(np.mean(cand)) if cand else 0.0,
    }


def maxt_sweep(
    cell_obs: dict[str, float], cell_nulls: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Max-T multiplicity correction — studentize BEFORE taking the max.

    Taking the max of raw statistics lets whichever cell happens to have the largest scale
    dominate the null, which under-corrects. Standardising first puts every cell on a
    common footing.

    Args:
        cell_obs: Observed statistic per cell.
        cell_nulls: Null draws per cell, all the same length.

    Returns:
        Per-cell ``z`` and family-wise-corrected ``p_fwer``.
    """
    keys = sorted(cell_obs)
    if not keys:
        return {}
    z_obs: dict[str, float] = {}
    z_null = []
    for k in keys:
        null = np.asarray(cell_nulls[k], dtype=float)
        mu = null.mean()
        sd = null.std(ddof=1) or 1.0
        z_obs[k] = (cell_obs[k] - mu) / sd
        z_null.append((null - mu) / sd)
    max_null = np.max(np.vstack(z_null), axis=0)
    b = len(max_null)
    return {
        k: {
            "z": z_obs[k],
            "p_fwer": float((1 + int(np.sum(max_null >= z_obs[k]))) / (1 + b)),
        }
        for k in keys
    }


def _dcov2(a: np.ndarray, b: np.ndarray) -> float:
    """Squared distance covariance from doubly-centered distance matrices."""
    return float((a * b).mean())


def _centered_distances(x: np.ndarray) -> np.ndarray:
    """Doubly-centered pairwise Euclidean distance matrix."""
    d = np.sqrt(np.maximum(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1), 0.0))
    return d - d.mean(0, keepdims=True) - d.mean(1, keepdims=True) + d.mean()


def dcor(x: np.ndarray, y: np.ndarray, perms: np.ndarray | None = None) -> dict[str, float]:
    """Distance correlation with an optional permutation null.

    A readout-free dependence measure. It answers a different question from PLS: PLS asks
    "can this particular linear readout decode it", dCor asks "is there any dependence at
    all". dCor positive with PLS null means information may exist that the chosen readout
    cannot reach — a materially different conclusion from "no information".

    Args:
        x: ``[n, p]`` first block.
        y: ``[n, q]`` second block.
        perms: Optional ``[n_perm, n]`` permutation index table.

    Returns:
        Dict with ``dcor`` and, when ``perms`` is given, ``z`` and ``p``.
    """
    a, b = _centered_distances(np.asarray(x, float)), _centered_distances(np.asarray(y, float))
    dcov2 = _dcov2(a, b)
    dvx, dvy = _dcov2(a, a), _dcov2(b, b)
    denom = np.sqrt(np.sqrt(max(dvx, 0.0) * max(dvy, 0.0)))
    obs = float(np.sqrt(max(dcov2, 0.0)) / denom) if denom > 0 else 0.0
    out = {"dcor": obs}
    if perms is not None and len(perms):
        null = np.empty(len(perms))
        for i, p in enumerate(perms):
            bp = b[np.ix_(p, p)]
            dc2 = _dcov2(a, bp)
            dn = np.sqrt(np.sqrt(max(dvx, 0.0) * max(_dcov2(bp, bp), 0.0)))
            null[i] = float(np.sqrt(max(dc2, 0.0)) / dn) if dn > 0 else 0.0
        s_hat, z = standardize(obs, null)
        out.update({"s_hat": s_hat, "z": z, "p": p_one_sided(obs, null)})
    return out


def equivalence_certifiable(
    s_hat_blind: float, sigma: float, s_hat_oracle: float, f: float = 0.25
) -> dict[str, Any]:
    """Whether a blind null may be reported as evidence of ABSENCE.

    A null is only meaningful if the design could have detected an effect worth caring
    about. The rule: the blind result must be bounded below ``f`` times the oracle's, with
    one-sided 95% confidence. That requires the oracle to have cleared ``1.645 / f`` sigma
    in the first place — otherwise the honest phrase is "not certifiable at f", not "null".

    Args:
        s_hat_blind: Blind centered statistic.
        sigma: Null standard deviation (shared scale).
        s_hat_oracle: Oracle centered statistic.
        f: Fraction of the oracle effect treated as negligible.

    Returns:
        Dict with ``certifiable``, ``bound``, ``threshold`` and ``required_oracle_sigma``.
    """
    required = 1.645 / f
    bound = s_hat_blind + 1.645 * sigma
    threshold = f * s_hat_oracle
    return {
        "certifiable": bool(sigma > 0 and s_hat_oracle > required * sigma and bound < threshold),
        "bound": float(bound),
        "threshold": float(threshold),
        "required_oracle_sigma": float(required),
        "oracle_sigma_achieved": float(s_hat_oracle / sigma) if sigma > 0 else 0.0,
    }
