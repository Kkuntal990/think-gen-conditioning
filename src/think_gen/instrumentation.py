"""Hard health metrics for the VLM-conditioning pathway (owner-mandated gate set).

Every metric maps to a measured failure signature of the 2026-06 run
(``docs/vlm-conditioning-rca.md``); a run may only graduate to a long 4xA100
training if ALL gates pass on a short instrumented probe:

  connector_between_clip_cos  trained run collapsed to 1.0000 (0.944 at init)
  within_clip_token_cos       the 128 latents degenerated to ONE token (1.0000)
  dose_ratio                  ||attn_vlm|| / ||attn_text|| per block — the dead
                              run injected a constant 1-23% bias (gate*2000)
  utilization                 ||v(text,plan) - v(text,null)|| / ||v|| — ~0 means
                              the hypothesis is not being tested at all
  branch_scale                gate/scale params stuck in a ~1e-3 random walk
  connector_grad_norms        exactly 0.0 upstream of the zero gate

The :class:`ConditioningMonitor` is intentionally passive: modules record into
it only when ``monitor.measuring`` is True (every ``every`` steps), so the hot
path costs nothing in between. Metrics are appended as JSON lines to
``<output>/conditioning_metrics.jsonl`` (one object per measure step) and
echoed to the logger; ``scripts/analysis/check_gates.py`` turns the tail of
that file into a PASS/FAIL table.

Multi-process note: create the monitor ONLY on the main rank (the training
wrapper does this); other ranks pass ``monitor=None`` everywhere.
"""

from __future__ import annotations

import json
import logging
import os
from collections import deque
from typing import Any

import torch

logger = logging.getLogger(__name__)

METRICS_FILENAME = "conditioning_metrics.jsonl"


def pairwise_cos_mean(x: torch.Tensor) -> float:
    """Mean off-diagonal pairwise cosine over rows of ``x`` ``[N, d]``."""
    if x.shape[0] < 2:
        return float("nan")
    xn = torch.nn.functional.normalize(x.float(), dim=-1)
    c = xn @ xn.T
    n = c.shape[0]
    return float((c.sum() - c.diag().sum()) / (n * (n - 1)))


class ConditioningMonitor:
    """Collects the six gate metrics during training and flushes JSONL records.

    Args:
        out_dir: directory the JSONL is written into (the run's OUTPUT_PATH).
        every: measure cadence in steps (connector/branch/scale/grad metrics).
        util_every: cadence for the utilization counterfactual (needs one extra
            no-grad model forward, so it is sampled more sparsely).
        buffer_size: rolling number of clip-mean connector outputs kept for the
            between-clip cosine.
    """

    def __init__(
        self,
        out_dir: str,
        every: int = 100,
        util_every: int = 500,
        buffer_size: int = 16,
    ) -> None:
        self.every = max(1, every)
        self.util_every = max(1, util_every)
        self.path = os.path.join(out_dir, METRICS_FILENAME)
        os.makedirs(out_dir, exist_ok=True)
        self._step = 0
        self._clip_means: deque[torch.Tensor] = deque(maxlen=buffer_size)
        self._pending: dict[str, Any] = {}
        self._branch: dict[int, dict[str, float]] = {}

    # ------------------------------------------------------------- cadence --
    @property
    def step_count(self) -> int:
        return self._step

    @property
    def measuring(self) -> bool:
        """True on steps where modules should record (checked in hot paths)."""
        return self._step % self.every == 0

    @property
    def util_due(self) -> bool:
        """True on steps where the null-plan counterfactual should be run."""
        return self._step % self.util_every == 0

    # ------------------------------------------------------------ recorders --
    def record_connector(self, tokens: torch.Tensor) -> None:
        """Record one clip's connector output ``[B, N, d]`` (B==1 in training)."""
        t = tokens.detach().float()
        for b in range(t.shape[0]):
            self._clip_means.append(t[b].mean(dim=0).cpu())
        tok = t[0]
        self._pending["within_clip_token_cos"] = round(pairwise_cos_mean(tok), 4)
        self._pending["connector_token_norm"] = round(float(tok.norm(dim=-1).mean()), 3)
        if len(self._clip_means) >= 2:
            stack = torch.stack(list(self._clip_means))
            self._pending["connector_between_clip_cos"] = round(pairwise_cos_mean(stack), 4)
            centered = stack - stack.mean(dim=0, keepdim=True)
            self._pending["connector_between_clip_cos_centered"] = round(
                pairwise_cos_mean(centered), 4
            )

    def record_branch(
        self,
        idx: int,
        text_out_norm: float,
        vlm_out_norm: float,
        scale: float,
        raw_ratio: float = 0.0,
    ) -> None:
        """Record one injected block's dose stats (called from the branch forward).

        ``text_out_norm``/``vlm_out_norm`` are the actual residual contributions
        (post-projection, ``scale`` already applied to the VLM side), so
        ``dose_ratio`` is the true share the VLM branch adds to the block output.
        ``raw_ratio`` = ‖attn_vlm‖/‖attn_text‖ pre-projection (the 76-364× the dead
        run showed) is kept for provenance.
        """
        self._branch[idx] = {
            "dose_ratio": round(vlm_out_norm / max(text_out_norm, 1e-9), 6),
            "raw_ratio": round(raw_ratio, 4),
            "scale": round(scale, 6),
        }

    def record_utilization(self, rel_diff: float) -> None:
        """Record ``||v(text,plan) - v(text,null)|| / ||v(text,plan)||`` (plan_util).

        Necessary-but-not-sufficient: the output CHANGES with the plan, but a
        random branch also changes it. :meth:`record_text_rescue` is the decisive
        semantic test.
        """
        self._pending["utilization"] = round(rel_diff, 6)

    def record_text_rescue(
        self, loss_null_text_plan: float, loss_null_text_null_plan: float
    ) -> None:
        """Record ``loss(null_text, plan) - loss(null_text, null_plan)`` (NEGATIVE = good).

        Emitted by the fixed-probe eval loop (not the training forward): with the
        text dropped, does the plan reduce the flow-matching loss? This directly
        answers whether the plan carries usable semantics. Also stores both raw
        losses for provenance.
        """
        self._pending["text_rescue"] = round(loss_null_text_plan - loss_null_text_null_plan, 6)
        self._pending["loss_null_text_plan"] = round(loss_null_text_plan, 6)
        self._pending["loss_null_text_null_plan"] = round(loss_null_text_null_plan, 6)

    def record_grad_groups(
        self, connector: torch.nn.Module, branches: list[torch.nn.Module]
    ) -> None:
        """Record per-group grad norms (call AFTER backward, BEFORE optimizer.step).

        Under DeepSpeed ZeRO the raw ``.grad`` may be unavailable on the module
        params; values then read 0/None and the probe harness (plain torch loop)
        is the authoritative source for this metric.
        """

        def group_norm(params: list[torch.nn.Parameter]) -> float | None:
            norms = [p.grad.norm() for p in params if p.grad is not None]
            return float(torch.stack(norms).norm()) if norms else None

        grads: dict[str, float | None] = {
            "proj_w": group_norm([connector.proj_w]),
            "latents": group_norm([connector.latents]),
            "resampler": group_norm(list(connector.blocks.parameters())),
        }
        branch_params: dict[str, list[torch.nn.Parameter]] = {}
        for br in branches:
            for name, p in br.named_parameters(recurse=True):
                if ".orig." in name or name.startswith("orig."):
                    continue  # frozen text path
                key = name.split(".")[0]
                branch_params.setdefault(key, []).append(p)
        for key, params in branch_params.items():
            grads[key] = group_norm(params)
        self._pending["grad_norms"] = {
            k: (round(v, 8) if v is not None else None) for k, v in grads.items()
        }

    def register_grad_hooks(
        self, connector: torch.nn.Module, branches: list[torch.nn.Module]
    ) -> None:
        """Register post-accumulate-grad hooks so grad norms are captured WITHOUT
        owning the training loop (DiffSynth's runner is opaque to us).

        Each hook fires after a param's ``.grad`` is finalised (before the optimizer
        step) and accumulates its norm into a group; the norms are flushed on the
        next :meth:`tick`. Works when grads are unpartitioned (plain DDP / ZeRO-1 —
        what E0b uses). Under ZeRO-2 the hook may not see a full ``.grad`` and the
        gate reads n/a, which is fine (E0a/E0b already established grad flow).
        """
        self._hook_groups: dict[str, float] = {}

        def make_hook(group: str):
            def _hook(p: torch.nn.Parameter) -> None:
                if p.grad is not None:
                    prev = self._hook_groups.get(group, 0.0)
                    self._hook_groups[group] = (prev**2 + float(p.grad.norm()) ** 2) ** 0.5

            return _hook

        named = [("proj_w", connector.proj_w), ("latents", connector.latents)]
        named += [(f"resampler:{n}", p) for n, p in connector.blocks.named_parameters()]
        for br in branches:
            for n, p in br.named_parameters(recurse=True):
                if ".orig." in n or n.startswith("orig."):
                    continue
                named.append((n.split(".")[0], p))
        for group, p in named:
            base = group.split(":")[0]
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(make_hook(base))

    # ---------------------------------------------------------------- flush --
    def tick(self) -> None:
        """Advance one training step; flush a JSONL record on measure steps."""
        # Fold hook-captured grad norms (E0b path) into the pending record, unless
        # record_grad_groups already set them (overfit harness / exact path).
        hook_grads = getattr(self, "_hook_groups", None)
        if self.measuring and hook_grads and "grad_norms" not in self._pending:
            self._pending["grad_norms"] = {k: round(v, 8) for k, v in hook_grads.items() if v > 0}
        if hook_grads is not None:
            self._hook_groups = {}  # reset each step (norms are per-backward)
        if self.measuring and (self._pending or self._branch):
            rec: dict[str, Any] = {"step": self._step, **self._pending}
            if self._branch:
                rec["blocks"] = {str(k): v for k, v in sorted(self._branch.items())}
                doses = [v["dose_ratio"] for v in self._branch.values()]
                scales = [abs(v["scale"]) for v in self._branch.values()]
                rec["dose_ratio_mean"] = round(sum(doses) / len(doses), 6)
                rec["branch_scale_mean"] = round(sum(scales) / len(scales), 6)
                rec["branch_scale_max"] = round(max(scales), 6)
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(
                "[cond-metrics] step=%d between_cos=%s within_cos=%s dose=%s scale_max=%s util=%s",
                self._step,
                rec.get("connector_between_clip_cos"),
                rec.get("within_clip_token_cos"),
                rec.get("dose_ratio_mean"),
                rec.get("branch_scale_max"),
                rec.get("utilization"),
            )
            self._pending = {}
            self._branch = {}
        self._step += 1


# --------------------------------------------------------------------------- #
# Gate evaluation (shared by check_gates.py and tests)
# --------------------------------------------------------------------------- #
#
# Two profiles, per the triage funnel (docs/vlm-conditioning-rca.md):
#   "kill"   — the pre-5k E0 200-500-step plumbing check. Only rejects BROKEN
#              plumbing (zero grads, dose explosion, immediate collapse). Loose
#              on liveness (the branch has barely trained yet).
#   "triage" — the 5k winner rule. The branch must be LIVE, STABLE, NON-COLLAPSED
#              and UTILIZED: input-sensitive connector, controlled dose, rising
#              plan_util, and (decisive) text_rescue < 0 — the plan reduces loss
#              when the text is dropped, i.e. it carries real semantics.
#
# text_rescue = loss(null_text, plan) - loss(null_text, null_plan); NEGATIVE is
# good. It is produced by the fixed-probe eval loop (not the training-forward
# monitor) and is the single most important 5k gate.

# step after which a "must be rising/live" gate starts being enforced
_WARMUP = {"branch_scale_max": 1000, "utilization": 2000, "text_rescue": 2000}


def _spec(profile: str) -> dict[str, tuple]:
    """Return ``{gate: (requirement_str, predicate(value)->bool)}`` for a profile."""
    if profile == "kill":
        return {
            # reject only if the connector output is already collapsed
            "connector_between_clip_cos": ("< 0.99 (reject collapse)", lambda v: v < 0.99),
            "within_clip_token_cos": ("< 0.999", lambda v: v < 0.999),
            # reject a dose explosion; permissive floor (barely trained)
            "dose_ratio_mean": ("in [1e-4, 0.5] (reject > 0.5x text)", lambda v: 1e-4 <= v <= 0.5),
            "branch_scale_max": ("> 0 (moving off init)", lambda v: v > 0),
            # the headline plumbing check: the dead run's was exactly 0.0
            "grad_norms": ("connector + branch groups all > 0", None),
        }
    if profile == "triage":
        return {
            "connector_between_clip_cos": ("< 0.98 & not stuck", lambda v: v < 0.98),
            "within_clip_token_cos": ("< 0.995", lambda v: v < 0.995),
            # sane band: below this = muted, above = distractor blow-up
            "dose_ratio_mean": ("in [0.01, 0.2]", lambda v: 0.01 <= v <= 0.2),
            "utilization": ("> 1e-2 after 2k (plan_util rising)", lambda v: v > 1e-2),
            # DECISIVE: plan reduces loss when text is dropped
            "text_rescue": ("< 0 after 2k (plan rescues null-text loss)", lambda v: v < 0),
            "branch_scale_max": ("> 5e-3 after 1k (dead run peaked 1.24e-3)", lambda v: v > 5e-3),
            "grad_norms": ("connector groups all > 0", None),
        }
    raise ValueError(f"unknown gate profile: {profile!r} (use 'kill' or 'triage')")


def evaluate_gates(
    records: list[dict], window: int = 20, profile: str = "triage"
) -> dict[str, dict]:
    """Evaluate the hard gates over the last ``window`` records for a ``profile``.

    Returns ``{gate: {value, passed, requirement}}``; ``passed`` is None when the
    metric is not yet applicable (before its warmup step, or not recorded).
    """
    tail = records[-window:]
    if not tail:
        return {}
    last_step = tail[-1].get("step", 0)
    specs = _spec(profile)

    def latest(key: str):
        vals = [r[key] for r in tail if key in r and r[key] is not None]
        return vals[-1] if vals else None

    out: dict[str, dict] = {}
    for gate, (requirement, predicate) in specs.items():
        if gate == "grad_norms":
            g = latest("grad_norms")
            present = {k: v for k, v in g.items() if v is not None} if g else {}
            out[gate] = {
                "value": present or None,
                "passed": (bool(present) and all(v > 0 for v in present.values()))
                if g is not None
                else None,
            }
        else:
            v = latest(gate)
            too_early = last_step <= _WARMUP.get(gate, 0)
            out[gate] = {
                "value": v,
                "passed": None if (v is None or too_early) else bool(predicate(v)),
            }
        out[gate]["requirement"] = requirement
    return out
