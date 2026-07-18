"""Plan-direction CFG (Form A, IP2P-nested) for the conditioned VBVR eval.

The chosen multi-condition guidance (decision memo, 2026-07): text T + plan P,
with the image condition I riding un-guided in **all** passes (Wan/CogVideoX
practice — ``input_image`` sits in DiffSynth's ``inputs_shared``):

    v̂ = v(neg, I, ∅P) + s_T·[v(T, I, ∅P) − v(neg, I, ∅P)] + s_P·[v(T, I, P) − v(T, I, ∅P)]

The inner delta is the plan's *marginal contribution given T and I* — the part
correlated with the text/image cancels inside the difference, so only the plan's
novel direction is amplified (InstructPix2Pix eq. 3 / DynamiCrafter nesting; the
always-strong condition anchors, the secondary one is guided as a conditional
marginal). s_P = 0 recovers today's baseline text-CFG **exactly**; s_P = 1 means
"include the plan un-amplified"; the sweep grid is {1.0, 1.5, 2.0}.

Three forwards per denoising step: (neg, ∅P), (T, ∅P), (T, P). The plan appears
in exactly one of them; the negative-prompt pass is **never** contaminated.

**The seam (why composition, not patching):** DiffSynth ``a205acb``
``WanVideoPipeline.__call__`` runs cond/uncond as two *sequential* ``model_fn``
calls per step when ``cfg_merge=False`` (the default) — posi first, nega second
— and merges them as ``nega + cfg_scale·(posi − nega)``. So instead of rewriting
the pipeline we return, from the posi slot, the surrogate

    X = v(T,I,∅P) + (s_P/s_T)·[v(T,I,P) − v(T,I,∅P)]

and DiffSynth's own merge then reproduces v̂ term-for-term (for s_T = 1 DiffSynth
skips the merge and uses X directly, which again equals v̂ because the s_T-scaled
outer delta collapses onto v(T,I,∅P) and the neg pass drops out). That structure
is not assumed: :func:`verify_cfg_seam` checks the pipeline source against
byte-exact anchors (the ``apply_clean_resume_patch.py`` discipline) and refuses
to run on drift.

Everything here is pure torch + duck-typing — unit-testable without DiffSynth.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

#: Memo defaults: s_T stays at DiffSynth's Wan TI2V default (baseline
#: comparability); s_P anchored on IP2P's secondary scale 1–1.5.
TEXT_CFG_SCALE_DEFAULT = 5.0
PLAN_CFG_SCALE_DEFAULT = 1.5


class PlanCFGDriftError(RuntimeError):
    """DiffSynth's CFG structure does not match the verified ``a205acb`` seam.

    Raised by :func:`verify_cfg_seam` (source anchors) and by
    :class:`NestedPlanCFG` (call-sequence invariants). Never swallow this as a
    per-sample failure — it means every sample's guidance would be silently
    wrong.
    """


# --------------------------------------------------------------------------- #
# guidance mixture math (pure functions)
# --------------------------------------------------------------------------- #
def nested_guidance(
    v_neg: torch.Tensor,
    v_text: torch.Tensor,
    v_plan: torch.Tensor,
    text_scale: float,
    plan_scale: float,
) -> torch.Tensor:
    """Reference Form A equation (the ground truth the composition must match).

    v̂ = v_neg + s_T·(v_text − v_neg) + s_P·(v_plan − v_text)

    Args:
        v_neg: v(neg, I, ∅P) — negative prompt, no plan.
        v_text: v(T, I, ∅P) — text, no plan.
        v_plan: v(T, I, P) — text + plan.
        text_scale: s_T (outer, text-vs-negative delta).
        plan_scale: s_P (inner, plan-marginal delta).
    """
    return v_neg + text_scale * (v_text - v_neg) + plan_scale * (v_plan - v_text)


def plan_guided_posi(
    v_text: torch.Tensor,
    v_plan: torch.Tensor,
    text_scale: float,
    plan_scale: float,
) -> torch.Tensor:
    """The surrogate returned to DiffSynth's *positive* CFG slot.

    X = v_text + (s_P/s_T)·(v_plan − v_text), chosen so DiffSynth's own merge
    ``v_neg + s_T·(X − v_neg)`` equals :func:`nested_guidance` exactly — and so
    does the ``cfg_scale == 1`` no-merge path, where X itself is v̂.

    ``plan_scale == 0`` returns ``v_text`` unchanged (bit-identical baseline
    text-CFG, the plan pass need not even run).

    Raises:
        ValueError: if ``text_scale == 0`` (the surrogate divides by s_T; a zero
            text scale is meaningless for CFG anyway).
    """
    if plan_scale == 0.0:
        return v_text
    if text_scale == 0.0:
        raise ValueError("text_scale (s_T) must be nonzero for nested plan-CFG")
    return v_text + (plan_scale / text_scale) * (v_plan - v_text)


def diffsynth_cfg_merge(
    v_posi: torch.Tensor, v_neg: torch.Tensor, cfg_scale: float
) -> torch.Tensor:
    """Replica of DiffSynth's CFG merge (wan_video.py@a205acb, incl. the s_T=1 skip).

    ``cfg_scale != 1``: ``v_neg + cfg_scale·(v_posi − v_neg)``; else ``v_posi``.
    Used by the tests to prove the composition path reproduces the full equation.
    """
    if cfg_scale != 1.0:
        return v_neg + cfg_scale * (v_posi - v_neg)
    return v_posi


# --------------------------------------------------------------------------- #
# exact-anchor verification of the CFG seam (fail loudly on DiffSynth drift)
# --------------------------------------------------------------------------- #
#: Byte-exact from ``WanVideoPipeline.__call__`` at ``a205acb`` (signature
#: defaults): sequential two-pass CFG (cfg_merge=False) at s_T = 5.0.
CFG_DEFAULTS_ANCHOR = "        cfg_scale: float = 5.0,\n        cfg_merge: bool = False,\n"

#: Byte-exact from the denoising loop at ``a205acb``: posi pass first, nega pass
#: second (sequential when not cfg_merge), merged as nega + s·(posi − nega).
#: NestedPlanCFG's call-order state machine is only valid under this structure.
CFG_SEAM_ANCHOR = (
    "            noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)\n"  # noqa: E501
    "            if cfg_scale != 1.0:\n"
    "                if cfg_merge:\n"
    "                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)\n"
    "                else:\n"
    "                    noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)\n"  # noqa: E501
    "                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)\n"  # noqa: E501
    "            else:\n"
    "                noise_pred = noise_pred_posi\n"
)


def verify_cfg_seam(pipeline_call_source: str) -> None:
    """Assert the pipeline's ``__call__`` still has the verified CFG structure.

    Pass ``inspect.getsource(type(pipe).__call__)``. Each anchor must appear
    **exactly once** — same discipline as ``apply_clean_resume_patch.py``: an
    upgraded/forked DiffSynth fails loudly here instead of silently producing
    wrong guidance.

    Raises:
        PlanCFGDriftError: if any anchor is missing or duplicated.
    """
    for name, anchor in (
        ("cfg-defaults (cfg_scale=5.0 / cfg_merge=False)", CFG_DEFAULTS_ANCHOR),
        ("cfg-merge block (sequential posi→nega + merge)", CFG_SEAM_ANCHOR),
    ):
        count = pipeline_call_source.count(anchor)
        if count != 1:
            raise PlanCFGDriftError(
                f"CFG seam anchor '{name}' found {count} times (expected 1) in the WAN "
                "pipeline's __call__ — DiffSynth drifted from the verified a205acb "
                "structure. Refusing to run nested plan-CFG (the call-order state "
                "machine would mis-assign posi/nega passes). Pin DiffSynth-Studio to "
                "a205acb, or fall back to --plan-cfg legacy."
            )


# --------------------------------------------------------------------------- #
# runtime pieces (duck-typed; no DiffSynth import)
# --------------------------------------------------------------------------- #
class PlanSwitch:
    """Holds one clip's conditioning tokens and flips them on/off across branches.

    ``switch(True)`` stashes :attr:`tokens` on every branch; ``switch(False)``
    stashes ``None`` (the branch then bypasses to the untouched text-only
    cross-attn — an *exact* null, not a zeroed embedding). Set :attr:`tokens`
    once per clip (from ``prime_inference_features``'s return value).
    """

    def __init__(self, branches: Iterable[Any]) -> None:
        self.branches = list(branches)
        self.tokens: torch.Tensor | None = None

    def __call__(self, on: bool) -> None:
        stash = self.tokens if on else None
        for branch in self.branches:
            branch.vlm_tokens = stash


class NestedPlanCFG:
    """``pipe.model_fn`` wrapper implementing Form A over DiffSynth's 2-pass CFG.

    DiffSynth (structure pinned by :func:`verify_cfg_seam`) calls ``model_fn``
    per denoising step as: posi(t), nega(t) — sequential, posi first — for
    ``cfg_scale != 1``, or just posi(t) for ``cfg_scale == 1``. This wrapper
    infers each call's role from that sequence (a **new** timestep value starts
    a step → posi; a **repeat** is the nega pass), and:

    * posi slot → runs the model twice — plan OFF (v_text) then plan ON
      (v_plan), batch-1 each — and returns :func:`plan_guided_posi`;
      ``plan_scale == 0`` skips the plan forward entirely (exact baseline);
    * nega slot → forces the plan OFF and passes through (the negative-prompt
      direction is never contaminated by the plan).

    Every structural violation (missing timestep, wrong call multiplicity, a
    batched ``cfg_merge`` invocation, an active TeaCache — its state may not
    advance twice per step) raises :class:`PlanCFGDriftError` instead of
    guessing. Deterministic given the
    seed: no RNG is consumed and the outer call order is unchanged.

    Call :meth:`reset` once per clip, before ``pipe(...)``.
    """

    def __init__(
        self,
        model_fn: Callable[..., torch.Tensor],
        set_plan: Callable[[bool], None],
        text_cfg_scale: float,
        plan_cfg_scale: float,
    ) -> None:
        if text_cfg_scale == 0.0:
            raise ValueError("text_cfg_scale (s_T) must be nonzero for nested plan-CFG")
        self._model_fn = model_fn
        self._set_plan = set_plan
        self.text_cfg_scale = float(text_cfg_scale)
        self.plan_cfg_scale = float(plan_cfg_scale)
        self._last_t: float | None = None
        self._calls_in_step = 0

    @property
    def _expect_nega(self) -> bool:
        # DiffSynth skips the nega pass entirely when cfg_scale == 1 (anchor-verified).
        return self.text_cfg_scale != 1.0

    def reset(self) -> None:
        """Clear the call-sequence state; call once per clip before ``pipe(...)``."""
        self._last_t = None
        self._calls_in_step = 0

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("cfg_merge"):
            raise PlanCFGDriftError(
                "nested plan-CFG requires SEQUENTIAL CFG passes (cfg_merge=False, the "
                "a205acb default); a batched cond+uncond call cannot be role-assigned."
            )
        if kwargs.get("tea_cache") is not None:
            raise PlanCFGDriftError(
                "nested plan-CFG is incompatible with an active TeaCache (the extra "
                "plan forward would advance its state twice per step); disable it."
            )
        t = kwargs.get("timestep")
        if t is None:
            raise PlanCFGDriftError(
                "model_fn called without a `timestep` kwarg — the a205acb denoising "
                "loop always passes it; cannot assign posi/nega CFG roles."
            )
        t_val = float(t.detach().flatten()[0].item()) if torch.is_tensor(t) else float(t)

        if self._last_t is None or t_val != self._last_t:
            # New timestep → this must be the positive pass of a fresh step.
            if self._last_t is not None and self._expect_nega and self._calls_in_step != 2:
                raise PlanCFGDriftError(
                    f"timestep advanced after {self._calls_in_step} model_fn call(s) at "
                    f"t={self._last_t}; expected exactly 2 (posi then nega) with "
                    f"cfg_scale={self.text_cfg_scale}."
                )
            self._last_t = t_val
            self._calls_in_step = 1
            return self._positive_pass(args, kwargs)

        # Repeated timestep → the negative-prompt pass of the same step.
        self._calls_in_step += 1
        if not self._expect_nega or self._calls_in_step != 2:
            raise PlanCFGDriftError(
                f"model_fn call #{self._calls_in_step} at the same timestep t={t_val} "
                f"(cfg_scale={self.text_cfg_scale}); the a205acb loop makes "
                f"{'2 calls (posi, nega)' if self._expect_nega else '1 call (posi only)'} "
                "per step."
            )
        self._set_plan(False)  # (b): the neg pass carries ∅P — never the plan
        return self._model_fn(*args, **kwargs)

    def _positive_pass(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
        self._set_plan(False)
        v_text = self._model_fn(*args, **kwargs)  # v(T, I, ∅P): exact branch bypass
        if self.plan_cfg_scale == 0.0:
            return v_text  # s_P = 0: exact baseline text-CFG, no plan forward at all
        self._set_plan(True)
        try:
            v_plan = self._model_fn(*args, **kwargs)  # v(T, I, P)
        finally:
            self._set_plan(False)  # the plan never leaks into any later pass
        return plan_guided_posi(v_text, v_plan, self.text_cfg_scale, self.plan_cfg_scale)
