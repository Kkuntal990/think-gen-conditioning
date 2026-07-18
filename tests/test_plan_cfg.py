"""Tests for the nested plan-direction CFG (Form A) — pure math + the model_fn router.

Fake tensors / fake model_fn only: no DiffSynth. The load-bearing property is that
the COMPOSITION path (router returns the posi surrogate → DiffSynth's own merge)
reproduces the full Form A equation exactly, and collapses to standard text-CFG
when the plan is absent or s_P is at its neutral value (0).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from think_gen.plan_cfg import (
    CFG_DEFAULTS_ANCHOR,
    CFG_SEAM_ANCHOR,
    PLAN_CFG_SCALE_DEFAULT,
    TEXT_CFG_SCALE_DEFAULT,
    NestedPlanCFG,
    PlanCFGDriftError,
    PlanSwitch,
    diffsynth_cfg_merge,
    nested_guidance,
    plan_guided_posi,
    verify_cfg_seam,
)


def _v(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, 4, generator=g, dtype=torch.float64)


# --------------------------------------------------------------------------- #
# guidance mixture math
# --------------------------------------------------------------------------- #
def test_composition_reproduces_full_equation() -> None:
    # v̂ = v_neg + s_T·(v_text − v_neg) + s_P·(v_plan − v_text) must fall out of
    # DiffSynth's own merge applied to the posi surrogate — across the memo grid.
    v_neg, v_text, v_plan = _v(0), _v(1), _v(2)
    for s_t in (TEXT_CFG_SCALE_DEFAULT, 2.0, 7.5):
        for s_p in (1.0, PLAN_CFG_SCALE_DEFAULT, 2.0, 3.0):
            surrogate = plan_guided_posi(v_text, v_plan, s_t, s_p)
            composed = diffsynth_cfg_merge(surrogate, v_neg, s_t)
            reference = nested_guidance(v_neg, v_text, v_plan, s_t, s_p)
            assert torch.allclose(composed, reference, rtol=1e-12, atol=1e-12)


def test_st_equal_one_no_merge_path_still_full_equation() -> None:
    # cfg_scale == 1 makes DiffSynth skip the merge and use the posi output
    # directly; the surrogate must then BE the full equation (v_neg drops out).
    v_neg, v_text, v_plan = _v(3), _v(4), _v(5)
    surrogate = plan_guided_posi(v_text, v_plan, 1.0, 1.5)
    composed = diffsynth_cfg_merge(surrogate, v_neg, 1.0)  # returns surrogate as-is
    reference = nested_guidance(v_neg, v_text, v_plan, 1.0, 1.5)
    assert torch.allclose(composed, reference, rtol=1e-12, atol=1e-12)


def test_sp_zero_is_exact_standard_cfg() -> None:
    # s_P = 0: the surrogate IS v_text (bit-identical — no plan math at all), so
    # the merge is exactly today's baseline text-CFG.
    v_neg, v_text, v_plan = _v(6), _v(7), _v(8)
    surrogate = plan_guided_posi(v_text, v_plan, 5.0, 0.0)
    assert surrogate is v_text  # untouched, not merely close
    composed = diffsynth_cfg_merge(surrogate, v_neg, 5.0)
    standard = v_neg + 5.0 * (v_text - v_neg)
    assert torch.equal(composed, standard)


def test_plan_absent_reduces_to_standard_cfg() -> None:
    # Fully redundant plan (v_plan == v_text): the inner delta vanishes and the
    # composition degrades gracefully to standard CFG for any s_P.
    v_neg, v_text = _v(9), _v(10)
    for s_p in (1.0, 1.5, 2.0):
        composed = diffsynth_cfg_merge(plan_guided_posi(v_text, v_text, 5.0, s_p), v_neg, 5.0)
        standard = v_neg + 5.0 * (v_text - v_neg)
        assert torch.allclose(composed, standard, rtol=1e-12, atol=1e-12)


def test_zero_text_scale_rejected() -> None:
    v_text, v_plan = _v(11), _v(12)
    with pytest.raises(ValueError):
        plan_guided_posi(v_text, v_plan, 0.0, 1.5)
    with pytest.raises(ValueError):
        NestedPlanCFG(lambda **k: v_text, lambda on: None, text_cfg_scale=0.0, plan_cfg_scale=1.5)


# --------------------------------------------------------------------------- #
# exact-anchor seam verification
# --------------------------------------------------------------------------- #
def test_verify_cfg_seam_accepts_pinned_structure() -> None:
    fake_call_source = (
        "    @torch.no_grad()\n    def __call__(\n        self,\n"
        + CFG_DEFAULTS_ANCHOR
        + "    ):\n        ...\n"
        + CFG_SEAM_ANCHOR
    )
    verify_cfg_seam(fake_call_source)  # must not raise


def test_verify_cfg_seam_rejects_missing_or_duplicated_anchor() -> None:
    with pytest.raises(PlanCFGDriftError):
        verify_cfg_seam(CFG_DEFAULTS_ANCHOR)  # merge block missing (drifted loop)
    with pytest.raises(PlanCFGDriftError):
        verify_cfg_seam(CFG_SEAM_ANCHOR)  # defaults missing (e.g. cfg_merge flipped)
    with pytest.raises(PlanCFGDriftError):
        verify_cfg_seam(CFG_DEFAULTS_ANCHOR + CFG_SEAM_ANCHOR + CFG_SEAM_ANCHOR)  # dup


# --------------------------------------------------------------------------- #
# PlanSwitch + router (fake branches, fake model_fn, simulated DiffSynth loop)
# --------------------------------------------------------------------------- #
def _rig(text_scale: float, plan_scale: float):
    """A fake denoiser rig: PlanSwitch over one fake branch + a recording model_fn.

    The fake model_fn output is a deterministic function of (timestep, plan-on,
    which prompt), so the expected Form A terms can be computed independently.
    """
    branch = SimpleNamespace(vlm_tokens=None)
    switch = PlanSwitch([branch])
    switch.tokens = torch.ones(1, 2, 4, dtype=torch.float64)  # sentinel: plan "on"
    calls: list[tuple[float, str, bool]] = []

    def fake_output(t: float, ctx: str, plan_on: bool) -> torch.Tensor:
        base = torch.full((1, 4), t / 1000.0, dtype=torch.float64)
        if ctx == "nega":
            base = base - 1.0
        if plan_on:
            base = base + 0.25
        return base

    def model_fn(**kwargs) -> torch.Tensor:  # noqa: ANN003
        t = float(kwargs["timestep"].flatten()[0])
        plan_on = branch.vlm_tokens is not None
        calls.append((t, kwargs["ctx"], plan_on))
        return fake_output(t, kwargs["ctx"], plan_on)

    router = NestedPlanCFG(model_fn, switch, text_cfg_scale=text_scale, plan_cfg_scale=plan_scale)
    return router, switch, branch, calls, fake_output


def test_router_reproduces_form_a_over_simulated_denoise_loop() -> None:
    s_t, s_p = 5.0, 1.5
    router, _switch, branch, calls, fake_output = _rig(s_t, s_p)
    for t in (999.0, 750.0, 500.0):
        ts = torch.tensor([t], dtype=torch.float64)
        posi = router(ctx="posi", timestep=ts)  # DiffSynth's posi slot
        nega = router(ctx="nega", timestep=ts)  # then the nega slot
        merged = diffsynth_cfg_merge(posi, nega, s_t)  # DiffSynth's own merge line
        expected = nested_guidance(
            fake_output(t, "nega", False),  # v(neg, I, ∅P)
            fake_output(t, "posi", False),  # v(T, I, ∅P)
            fake_output(t, "posi", True),  # v(T, I, P)
            s_t,
            s_p,
        )
        assert torch.allclose(merged, expected, rtol=1e-12, atol=1e-12)
    # (b) of the memo: per step exactly [text ∅P, plan P, nega ∅P] — the plan is
    # in exactly one forward and NEVER in the negative-prompt pass.
    per_step = [calls[i : i + 3] for i in range(0, len(calls), 3)]
    for step in per_step:
        assert [(c[1], c[2]) for c in step] == [("posi", False), ("posi", True), ("nega", False)]
    assert branch.vlm_tokens is None  # plan left OFF after every step


def test_router_sp_zero_skips_plan_forward_entirely() -> None:
    router, _switch, branch, calls, fake_output = _rig(5.0, 0.0)
    for t in (999.0, 750.0):
        ts = torch.tensor([t], dtype=torch.float64)
        posi = router(ctx="posi", timestep=ts)
        router(ctx="nega", timestep=ts)
        assert torch.equal(posi, fake_output(t, "posi", False))  # untouched v_text
    assert len(calls) == 4  # 2 forwards/step: exact baseline cost and protocol
    assert all(plan_on is False for _t, _ctx, plan_on in calls)  # plan never on


def test_router_cfg_scale_one_expects_single_posi_pass() -> None:
    router, _switch, _branch, calls, _fake = _rig(1.0, 1.5)
    router(ctx="posi", timestep=torch.tensor([999.0]))
    router(ctx="posi", timestep=torch.tensor([750.0]))  # next step: fine, no nega due
    assert [(c[1], c[2]) for c in calls] == [
        ("posi", False),
        ("posi", True),
        ("posi", False),
        ("posi", True),
    ]
    with pytest.raises(PlanCFGDriftError):  # a nega call would mean structure drift
        router(ctx="nega", timestep=torch.tensor([750.0]))


def test_router_drift_third_call_at_same_timestep_raises() -> None:
    router, _switch, _branch, _calls, _fake = _rig(5.0, 1.5)
    ts = torch.tensor([999.0])
    router(ctx="posi", timestep=ts)
    router(ctx="nega", timestep=ts)
    with pytest.raises(PlanCFGDriftError):
        router(ctx="???", timestep=ts)


def test_router_drift_timestep_advances_before_nega_raises() -> None:
    router, _switch, _branch, _calls, _fake = _rig(5.0, 1.5)
    router(ctx="posi", timestep=torch.tensor([999.0]))
    with pytest.raises(PlanCFGDriftError):  # nega for t=999 never happened
        router(ctx="posi", timestep=torch.tensor([750.0]))


def test_router_missing_timestep_teacache_or_cfg_merge_raise() -> None:
    router, _switch, _branch, _calls, _fake = _rig(5.0, 1.5)
    with pytest.raises(PlanCFGDriftError):
        router(ctx="posi")  # no timestep kwarg
    with pytest.raises(PlanCFGDriftError):
        router(ctx="posi", timestep=torch.tensor([999.0]), tea_cache=object())
    with pytest.raises(PlanCFGDriftError):  # batched cond+uncond: roles unassignable
        router(ctx="posi", timestep=torch.tensor([999.0]), cfg_merge=True)


def test_router_reset_starts_a_fresh_clip() -> None:
    router, _switch, _branch, _calls, _fake = _rig(5.0, 1.5)
    ts = torch.tensor([999.0])
    router(ctx="posi", timestep=ts)
    router(ctx="nega", timestep=ts)
    router.reset()  # new clip may reuse the same timestep grid
    router(ctx="posi", timestep=ts)
    router(ctx="nega", timestep=ts)


def test_plan_switch_toggles_all_branches() -> None:
    b1, b2 = SimpleNamespace(vlm_tokens=None), SimpleNamespace(vlm_tokens=None)
    switch = PlanSwitch([b1, b2])
    switch.tokens = torch.zeros(1, 2, 4)
    switch(True)
    assert b1.vlm_tokens is switch.tokens and b2.vlm_tokens is switch.tokens
    switch(False)
    assert b1.vlm_tokens is None and b2.vlm_tokens is None
