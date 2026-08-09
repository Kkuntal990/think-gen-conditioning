"""Frisch–Waugh–Lovell residualization — the leak-removal step.

Everything predictable from the first frame and the task prompt is removed from BOTH sides
before any test runs. Without this, "the scene contains a red ball" — true at the start and
the end, and visible to every arm — would drive an apparent blind→oracle correspondence
that has nothing to do with the future.

The regression is **cross-fitted**: the nuisance model is fit on training rows and applied
to held-out rows, so the residual for a test clip never saw that clip. Fitting on all 500
first is the classic version of this bug and it manufactures signal.

Regularisation strength matters in a specific, asymmetric way and is chosen deliberately:
an over-flexible nuisance model absorbs the real signal and causes a **false null**, while
an under-flexible one leaves confounding and causes a **false positive**. One shared alpha
is selected by inner CV on training rows only, biasing toward the *conservative* side.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from think_gen import planprobe as C


def _rows_sha(x: np.ndarray) -> str:
    """Stable hash of the rows a transform was fit on, for provenance."""
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


@dataclass
class FittedTransform:
    """Provenance for anything fit from data.

    ``fit_rows_sha`` is ``None`` **only** for the random projection, which is fit-free. Any
    other transform carrying ``None`` is a bug: it means something was applied without a
    record of which rows produced it.

    Attributes:
        kind: Transform name.
        fit_rows_sha: Hash of the training rows, or None for fit-free transforms.
        params: Small scalars worth recording (e.g. the chosen alpha).
    """

    kind: str
    fit_rows_sha: str | None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the run record."""
        return {"kind": self.kind, "fit_rows_sha": self.fit_rows_sha, "params": self.params}


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form multi-output ridge with an intercept.

    Args:
        x: ``[n, p]`` design.
        y: ``[n, q]`` targets.
        alpha: L2 penalty (not applied to the intercept).

    Returns:
        ``[p + 1, q]`` coefficients with the intercept in the last row.
    """
    n, p = x.shape
    xc = np.hstack([x, np.ones((n, 1), dtype=x.dtype)])
    penalty = np.eye(p + 1, dtype=x.dtype) * alpha
    penalty[-1, -1] = 0.0
    gram = xc.T @ xc + penalty
    return np.linalg.solve(gram, xc.T @ y)


def ridge_predict(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Apply :func:`ridge_fit` coefficients.

    Args:
        coef: ``[p + 1, q]`` from :func:`ridge_fit`.
        x: ``[m, p]`` design.

    Returns:
        ``[m, q]`` predictions.
    """
    return np.hstack([x, np.ones((x.shape[0], 1), dtype=x.dtype)]) @ coef


def pick_alpha(
    b_train: np.ndarray,
    y_train: np.ndarray,
    families_train: list[str],
    inner_k: int = C.INNER_K,
    grid: np.ndarray | None = None,
) -> float:
    """Choose one shared ridge alpha by grouped inner CV on training rows only.

    A single alpha is used for every residualized block so that the blind and oracle sides
    are shrunk identically — a per-block alpha would let the two arms be residualized to
    different degrees, which is itself a confound.

    Args:
        b_train: ``[n, p]`` nuisance features (first frame + task).
        y_train: ``[n, q]`` block being residualized.
        families_train: Family label per training row.
        inner_k: Inner fold count.
        grid: Alpha grid; defaults to the preregistered lattice.

    Returns:
        The alpha minimising held-out squared error.
    """
    from think_gen.planprobe.folds import group_kfold

    grid = C.ALPHA_GRID if grid is None else grid
    folds = group_kfold(families_train, k=inner_k, seed=17)
    n = b_train.shape[0]
    best_alpha, best_err = float(grid[0]), np.inf
    for alpha in grid:
        err = 0.0
        for test in folds:
            mask = np.ones(n, dtype=bool)
            mask[test] = False
            coef = ridge_fit(b_train[mask], y_train[mask], float(alpha))
            resid = y_train[test] - ridge_predict(coef, b_train[test])
            err += float((resid**2).sum())
        if err < best_err:
            best_alpha, best_err = float(alpha), err
    return best_alpha


def crossfit_residualize(
    z: np.ndarray,
    b: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, FittedTransform]:
    """Remove ``E[Z | B]`` from both train and test rows, fitting on train only.

    Args:
        z: ``[n, q]`` block to residualize (features or target).
        b: ``[n, p]`` nuisance features.
        train_idx: Training row indices.
        test_idx: Held-out row indices.
        alpha: Ridge penalty from :func:`pick_alpha`.

    Returns:
        ``(z_train_resid, z_test_resid, provenance)``.
    """
    coef = ridge_fit(b[train_idx], z[train_idx], alpha)
    z_tr = z[train_idx] - ridge_predict(coef, b[train_idx])
    z_te = z[test_idx] - ridge_predict(coef, b[test_idx])
    prov = FittedTransform("ridge_nuisance", _rows_sha(b[train_idx]), {"alpha": alpha})
    return z_tr, z_te, prov
