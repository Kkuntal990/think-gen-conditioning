def test_svd_safe_matches_numpy_and_survives_nonconvergence() -> None:
    """The Gram fallback must reproduce a real SVD, not merely return something.

    Guards a platform trap: macOS Accelerate raises ``SVD did not converge`` at rank 64 on
    designs the cluster's BLAS handles, which would make an analysis reproducible only on the
    machine it first ran on.
    """
    import numpy as np

    from think_gen.planprobe.pls import svd_safe

    rng = np.random.default_rng(20260808)
    for n, p in ((40, 120), (120, 40), (50, 50)):
        a = rng.standard_normal((n, p))
        a = a @ np.diag(np.linspace(1.0, 1e-9, p)) if p <= a.shape[1] else a  # ill-conditioned
        u, s, vt = svd_safe(a)
        s_ref = np.linalg.svd(a, compute_uv=False)
        k = min(n, p)
        # singular values agree
        np.testing.assert_allclose(s[:k], s_ref[:k], rtol=1e-6, atol=1e-9)
        # and the factorisation actually reconstructs A
        np.testing.assert_allclose(u[:, :k] * s[:k] @ vt[:k], a, rtol=1e-6, atol=1e-8)

    # Force the fallback path and check it still reconstructs.
    real_svd = np.linalg.svd

    def boom(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    np.linalg.svd = boom
    try:
        a = rng.standard_normal((30, 80))
        u, s, vt = svd_safe(a)
    finally:
        np.linalg.svd = real_svd
    np.testing.assert_allclose(u[:, :30] * s[:30] @ vt[:30], a, rtol=1e-6, atol=1e-8)
