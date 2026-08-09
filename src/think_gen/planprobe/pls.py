"""Low-rank PLS2 readout, plus the row-space reduction that makes permutation affordable.

Rank is **not** fixed at 8. That was measured to be unable to detect a perfect source (a
SigLIP embedding of the true final frame reached only z = +2.1, below the design's own
detection threshold), because the residual is ~65% between-family variance and rank-8
spends its capacity on structure the within-family null then discards. PF-0 selects the
rank from a predeclared lattice against a known-perfect source, before any arm data exists.

:func:`rowspace_reduce` is what makes 5000 permutations tractable: PLS weights live in the
training rows' row space and the deflation chain stays there, so projecting onto the right
singular vectors of X_train gives *identical* predictions at 4096 → ≤400 columns.
"""

from __future__ import annotations

import numpy as np


def svd_safe(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``np.linalg.svd(a, full_matrices=False)`` that survives LAPACK non-convergence.

    The divide-and-conquer driver (``gesdd``) behind NumPy's SVD raises
    ``LinAlgError: SVD did not converge`` on some ill-conditioned inputs, and whether it does
    is **platform-dependent** — macOS Accelerate fails at rank 64 on designs that the
    cluster's BLAS decomposes without complaint. That would make an analysis reproducible
    only on the machine it first ran on, so fall back to an eigendecomposition of the smaller
    Gram matrix: ``eigh`` is far more forgiving, and for a real matrix the eigenvectors of
    ``AAᵀ``/``AᵀA`` are exactly the singular vectors.

    Args:
        a: ``[n, p]`` real matrix.

    Returns:
        ``(u, s, vt)`` with singular values in descending order, matching
        ``np.linalg.svd(..., full_matrices=False)`` up to sign conventions.
    """
    try:
        return np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        pass
    a64 = np.asarray(a, dtype=np.float64)
    n, p = a64.shape
    if n <= p:  # eigendecompose the n x n Gram
        w, u = np.linalg.eigh(a64 @ a64.T)
        order = np.argsort(w)[::-1]
        s = np.sqrt(np.clip(w[order], 0.0, None))
        u = u[:, order]
        vt = np.zeros((s.size, p), dtype=np.float64)
        nz = s > 0
        vt[nz] = (a64.T @ u[:, nz] / s[nz]).T
        return u, s, vt
    w, v = np.linalg.eigh(a64.T @ a64)  # eigendecompose the p x p Gram
    order = np.argsort(w)[::-1]
    s = np.sqrt(np.clip(w[order], 0.0, None))
    v = v[:, order]
    u = np.zeros((n, s.size), dtype=np.float64)
    nz = s > 0
    u[:, nz] = a64 @ v[:, nz] / s[nz]
    return u, s, v.T


def rowspace_reduce(
    x_train: np.ndarray, x_test: np.ndarray, tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray]:
    """Project onto the training rows' row space — exact, not approximate.

    Args:
        x_train: ``[n_train, p]`` centered training design.
        x_test: ``[n_test, p]`` centered test design.
        tol: Relative singular-value cutoff.

    Returns:
        ``(x_train @ V, x_test @ V)`` with ``V`` the retained right singular vectors.
    """
    _, s, vt = svd_safe(x_train)
    keep = s > (s[0] * tol if s.size and s[0] > 0 else 0.0)
    v = vt[keep].T
    return x_train @ v, x_test @ v


def pls2(xc: np.ndarray, yc: np.ndarray, k: int) -> np.ndarray:
    """NIPALS PLS2 regression coefficients.

    Args:
        xc: ``[n, p]`` column-centered predictors.
        yc: ``[n, q]`` column-centered targets.
        k: Number of latent components.

    Returns:
        ``[p, q]`` coefficient matrix mapping centered X to centered Y.
    """
    x, y = xc.astype(np.float64).copy(), yc.astype(np.float64).copy()
    p = x.shape[1]
    k = max(1, min(k, min(x.shape[0] - 1, p) if x.shape[0] > 1 else 1))
    ws, ps, qs = [], [], []
    for _ in range(k):
        cov = x.T @ y
        if not np.isfinite(cov).all() or np.allclose(cov, 0):
            break
        # Dominant left singular vector of the cross-covariance = first PLS weight.
        u, _, _ = svd_safe(cov)
        w = u[:, 0]
        t = x @ w
        tt = float(t @ t)
        if tt <= 1e-12:
            break
        p_load = (x.T @ t) / tt
        q_load = (y.T @ t) / tt
        x -= np.outer(t, p_load)
        y -= np.outer(t, q_load)
        ws.append(w)
        ps.append(p_load)
        qs.append(q_load)
    if not ws:
        return np.zeros((p, yc.shape[1]), dtype=np.float64)
    w_mat, p_mat, q_mat = np.array(ws).T, np.array(ps).T, np.array(qs).T
    # R = W (P^T W)^-1 maps X directly onto the latent scores.
    r_mat = w_mat @ np.linalg.pinv(p_mat.T @ w_mat)
    return r_mat @ q_mat.T


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, k: int) -> np.ndarray:
    """Center, reduce, fit PLS2 on train and predict test.

    Args:
        x_train: ``[n_train, p]`` predictors.
        y_train: ``[n_train, q]`` targets.
        x_test: ``[n_test, p]`` predictors.
        k: Latent rank.

    Returns:
        ``[n_test, q]`` predictions in the original target units.
    """
    xm, ym = x_train.mean(0, keepdims=True), y_train.mean(0, keepdims=True)
    xtr, xte = rowspace_reduce(x_train - xm, x_test - xm)
    coef = pls2(xtr, y_train - ym, k)
    return xte @ coef + ym


def fit_gamma(pred_inner: np.ndarray, y_inner: np.ndarray) -> float:
    """Scalar shrinkage calibrating predicted magnitude on held-out inner rows.

    Low-rank PLS predictions are systematically over-scaled; a single scalar fit inside the
    training fold corrects that without adding capacity.

    Args:
        pred_inner: ``[n, q]`` inner-fold predictions.
        y_inner: ``[n, q]`` inner-fold truth.

    Returns:
        The least-squares scale factor, clipped to ``[0, 2]``.
    """
    num = float((pred_inner * y_inner).sum())
    den = float((pred_inner * pred_inner).sum())
    if den <= 1e-12:
        return 0.0
    return float(np.clip(num / den, 0.0, 2.0))
