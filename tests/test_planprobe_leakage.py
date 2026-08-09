"""Leakage guards — the tests that stop this probe from fooling us.

Each test encodes one way the analysis could report a positive with no real information.
They are written as poisoning experiments: corrupt exactly one thing, assert the pipeline
either refuses or fails to find signal.
"""

from __future__ import annotations

import numpy as np
import pytest

from think_gen.planprobe import fwl, pls, represent, stats
from think_gen.planprobe.folds import group_kfold, within_family_permutations
from think_gen.planprobe.parity import (
    IMG_QUARANTINE,
    assert_parity,
    assert_prompt_clause_parity,
    build_manifest,
    clip_seed,
    gpu_arch,
)

LIBS = {"torch": "2.4.0", "transformers": "4.56.2", "vllm": "0.23.0"}


def _fams(n_fam: int = 20, per: int = 5) -> list[str]:
    return [f"F-{i}" for i in range(n_fam) for _ in range(per)]


# --- parity: arms may not be joined unless produced identically -------------------------


def test_arms_with_same_pipeline_join() -> None:
    a = build_manifest("blind", "NVIDIA-RTX-A6000", LIBS)
    b = build_manifest("oracle_a", "NVIDIA-RTX-A6000", LIBS)
    assert_parity([a, b])  # must not raise
    assert a.arm_hash != b.arm_hash, "declared differences must still be distinguishable"


def test_arms_on_different_gpu_architectures_refuse_to_join() -> None:
    """A100 vs H100 can genuinely shift bf16 numerics; that is a Test C confound."""
    a = build_manifest("blind", "NVIDIA-A100-SXM4-80GB", LIBS)
    b = build_manifest("oracle_a", "NVIDIA-H100-80GB-HBM3", LIBS)
    with pytest.raises(ValueError, match="multiple GPU ARCHITECTURES"):
        assert_parity([a, b])


def test_same_architecture_different_sku_is_allowed() -> None:
    """SXM4 and PCIe A100s are both GA100 — identical bf16 arithmetic.

    Rejecting this would reject the mixed sets Nautilus actually schedules, since a single
    affinity list spans both variants.
    """
    a = build_manifest("blind", "NVIDIA-A100-SXM4-80GB", LIBS)
    b = build_manifest("oracle_a", "NVIDIA-A100-80GB-PCIe", LIBS)
    assert_parity([a, b])


def test_gpu_arch_normalisation() -> None:
    assert gpu_arch("NVIDIA-A100-SXM4-80GB") == "A100"
    assert gpu_arch("NVIDIA-A100-80GB-PCIe") == "A100"
    assert gpu_arch("NVIDIA-H100-80GB-HBM3") == "H100"
    assert gpu_arch("NVIDIA-RTX-A6000") == "A6000"
    assert gpu_arch("NVIDIA-L40S") == "L40S"


def test_gpu_product_is_not_hashed_but_still_checked() -> None:
    """Hashing the SKU would force every shard onto one product at schedule time."""
    a = build_manifest("blind", "NVIDIA-L40S", LIBS)
    b = build_manifest("oracle_a", "NVIDIA-L40S", LIBS)
    assert a.parity_hash == b.parity_hash
    assert_parity([a, b])


def test_unsafe_override_poisons_the_join() -> None:
    """An override must break the join loudly, not emit a warning nobody reads."""
    a = build_manifest("blind", "NVIDIA-RTX-A6000", LIBS)
    b = build_manifest("oracle_a", "NVIDIA-RTX-A6000", LIBS, overrides={"top_p": 1.0})
    with pytest.raises(ValueError, match="unsafe-override"):
        assert_parity([a, b])


def test_library_drift_refuses_to_join() -> None:
    a = build_manifest("blind", "NVIDIA-RTX-A6000", LIBS)
    b = build_manifest("oracle_a", "NVIDIA-RTX-A6000", {**LIBS, "transformers": "5.14.1"})
    with pytest.raises(ValueError, match="parity_hash mismatch"):
        assert_parity([a, b])


def test_prompt_clauses_are_byte_identical() -> None:
    """If the two prompts' output schemas diverge, the contrast is no longer matched."""
    assert_prompt_clause_parity()


def test_oracle_final_frame_is_quarantined() -> None:
    """Image 2 on oracle arms IS the answer; it must be marked unusable as a feature."""
    assert IMG_QUARANTINE["oracle_a"] == [1]
    assert IMG_QUARANTINE["oracle_b"] == [1]
    assert "blind" not in IMG_QUARANTINE


def test_clip_seed_is_deterministic_and_arm_salted() -> None:
    assert clip_seed("a/b/c.mp4", 0) == clip_seed("a/b/c.mp4", 0)
    assert clip_seed("a/b/c.mp4", 0) != clip_seed("a/b/c.mp4", 0xA5A5)
    assert clip_seed("a/b/c.mp4", 0) != clip_seed("a/b/d.mp4", 0)


# --- folds: a family must never straddle the split ---------------------------------------


def test_group_kfold_never_splits_a_family() -> None:
    fams = _fams()
    folds = group_kfold(fams, k=5, seed=0)
    assert sum(len(f) for f in folds) == len(fams)
    for fold in folds:
        touched = {fams[i] for i in fold}
        for f in touched:
            in_fold = {i for i in fold if fams[i] == f}
            everywhere = {i for i, x in enumerate(fams) if x == f}
            assert in_fold == everywhere, "family split across folds = leakage"


def test_within_family_permutation_preserves_family_membership() -> None:
    """Permuting globally would let task identity carry a 'significant' result."""
    fams = _fams()
    table = within_family_permutations(fams, n_perm=25, seed=0)
    for perm in table:
        for i, j in enumerate(perm):
            assert fams[i] == fams[j]


# --- residualization: fit on train only ---------------------------------------------------


def test_residualization_is_crossfit_not_global() -> None:
    """A nuisance model fit on all rows removes signal from the rows it is scoring."""
    rng = np.random.default_rng(0)
    n = 100
    b = rng.standard_normal((n, 4))
    z = b @ rng.standard_normal((4, 3)) + 0.01 * rng.standard_normal((n, 3))
    tr, te = np.arange(80), np.arange(80, 100)
    z_tr, z_te, prov = fwl.crossfit_residualize(z, b, tr, te, alpha=1.0)
    assert z_tr.shape == (80, 3) and z_te.shape == (20, 3)
    assert prov.fit_rows_sha is not None, "every fitted transform must record its fit rows"
    # Train residuals are smaller than test residuals: the model saw train, not test.
    assert (z_tr**2).mean() <= (z_te**2).mean() + 1e-9


def test_random_projection_is_fit_free_and_stable() -> None:
    """The RP is the ONLY transform allowed outside the fold loop, because it uses no data."""
    a = represent.build_rp(seed=123, d_in=32, k=8)
    b = represent.build_rp(seed=123, d_in=32, k=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, represent.build_rp(seed=124, d_in=32, k=8))


def test_fold_norm_is_fit_on_training_rows_only() -> None:
    rng = np.random.default_rng(1)
    pooled = rng.standard_normal((40, 2, 8, 16)).astype(np.float32)
    norm = represent.fit_fold_norm(pooled[:30])
    a = norm.apply(pooled[30:])
    norm_all = represent.fit_fold_norm(pooled)
    assert not np.allclose(a, norm_all.apply(pooled[30:])), "norm must depend on train rows"


# --- the headline guard: pure noise must not produce signal -------------------------------


def test_pipeline_finds_nothing_in_pure_noise() -> None:
    """End-to-end negative control. If this ever fails, every positive is suspect."""
    rng = np.random.default_rng(7)
    fams = _fams(20, 5)
    n = len(fams)
    x = rng.standard_normal((n, 60))
    y = rng.standard_normal((n, 5))  # independent of x by construction

    scores = []
    for test in group_kfold(fams, k=5, seed=0):
        mask = np.ones(n, dtype=bool)
        mask[test] = False
        pred = pls.fit_predict(x[mask], y[mask], x[test], k=8)
        num = (pred * y[test]).sum(1)
        den = np.linalg.norm(pred, axis=1) * np.linalg.norm(y[test], axis=1) + 1e-9
        scores.extend((num / den).tolist())

    null = rng.standard_normal(400) * np.std(scores)
    _, z = stats.standardize(float(np.mean(scores)), null)
    assert abs(z) < 3.0, f"noise produced |z|={abs(z):.2f}; pipeline manufactures signal"


def test_rowspace_reduction_is_exact() -> None:
    """The speed trick must not change predictions, or the permutation null is invalid."""
    rng = np.random.default_rng(3)
    xtr, ytr, xte = (
        rng.standard_normal((40, 200)),
        rng.standard_normal((40, 4)),
        rng.standard_normal((10, 200)),
    )
    xm, ym = xtr.mean(0, keepdims=True), ytr.mean(0, keepdims=True)
    full = (xte - xm) @ pls.pls2(xtr - xm, ytr - ym, 8) + ym
    reduced = pls.fit_predict(xtr, ytr, xte, k=8)
    assert np.allclose(full, reduced, atol=1e-8)


def test_equivalence_needs_a_strong_positive_control() -> None:
    """'Null' is not sayable unless the oracle cleared 1.645/f sigma."""
    weak = stats.equivalence_certifiable(0.0, sigma=0.008, s_hat_oracle=0.02, f=0.25)
    assert not weak["certifiable"]
    strong = stats.equivalence_certifiable(0.0, sigma=0.008, s_hat_oracle=0.20, f=0.25)
    assert strong["certifiable"]
    assert weak["required_oracle_sigma"] == pytest.approx(6.58, rel=1e-2)


def test_derangement_has_no_fixed_points_within_family() -> None:
    """The Test C sham must pair every clip with a DIFFERENT sibling, never itself."""
    from think_gen.planprobe.folds import within_family_derangement

    fams = _fams(20, 5)
    d = within_family_derangement(fams, seed=3)
    assert len(d) == len(fams)
    for i, j in enumerate(d):
        assert fams[i] == fams[j], "sham must stay within family"
        assert i != int(j), "sham must not pair a clip with itself"


def test_derangement_leaves_singleton_families_alone() -> None:
    """A family of one cannot be deranged; it must be reported, not silently mispaired."""
    from think_gen.planprobe.folds import within_family_derangement

    fams = ["A", "A", "B"]
    d = within_family_derangement(fams, seed=0)
    assert d[2] == 2
    assert {int(d[0]), int(d[1])} == {0, 1} and d[0] != 0
