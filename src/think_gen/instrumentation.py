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
        self, idx: int, attn_text_norm: float, attn_vlm_norm: float, scale: float
    ) -> None:
        """Record one injected block's dose stats (called from the branch forward)."""
        self._branch[idx] = {
            "dose_ratio": round(scale * attn_vlm_norm / max(attn_text_norm, 1e-9), 6),
            "raw_ratio": round(attn_vlm_norm / max(attn_text_norm, 1e-9), 4),
            "scale": round(scale, 6),
        }

    def record_utilization(self, rel_diff: float) -> None:
        """Record ``||v(text,plan) - v(text,null)|| / ||v(text,plan)||``."""
        self._pending["utilization"] = round(rel_diff, 6)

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

    # ---------------------------------------------------------------- flush --
    def tick(self) -> None:
        """Advance one training step; flush a JSONL record on measure steps."""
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

# Provisional thresholds — calibrate in S0 and tighten. Each tuple is
# (predicate over the aggregated tail window, human-readable requirement).
GATE_SPECS: dict[str, str] = {
    "connector_between_clip_cos": "< 0.995 (dead run: 1.0000)",
    "within_clip_token_cos": "< 0.99 (dead run: 1.0000)",
    "dose_ratio_mean": "in [1e-4, 2.0] (muted vs blow-up)",
    "utilization": "> 1e-3 once step > 2000 (dead run: ~0)",
    "branch_scale_max": "> 5e-3 once step > 1000 (dead run peaked at 1.24e-3 — "
    "pure noise; threshold sits above that floor, below the 0.01 healthy init)",
    "grad_norms": "connector groups all > 0 when present (dead run: exactly 0.0)",
}


def evaluate_gates(records: list[dict], window: int = 20) -> dict[str, dict]:
    """Evaluate the six hard gates over the last ``window`` records.

    Returns ``{gate: {value, passed, requirement}}``; ``passed`` is None when
    the metric is not yet applicable (too early / not recorded).
    """
    tail = records[-window:]
    if not tail:
        return {}
    last_step = tail[-1].get("step", 0)

    def latest(key: str):
        vals = [r[key] for r in tail if key in r and r[key] is not None]
        return vals[-1] if vals else None

    out: dict[str, dict] = {}

    v = latest("connector_between_clip_cos")
    out["connector_between_clip_cos"] = {"value": v, "passed": None if v is None else v < 0.995}

    v = latest("within_clip_token_cos")
    out["within_clip_token_cos"] = {"value": v, "passed": None if v is None else v < 0.99}

    v = latest("dose_ratio_mean")
    out["dose_ratio_mean"] = {"value": v, "passed": None if v is None else (1e-4 <= v <= 2.0)}

    v = latest("utilization")
    out["utilization"] = {
        "value": v,
        "passed": None if (v is None or last_step <= 2000) else v > 1e-3,
    }

    v = latest("branch_scale_max")
    out["branch_scale_max"] = {
        "value": v,
        # NOT 1e-3: the dead run's random-walk gates peaked at 1.24e-3 and would
        # sneak past (the original Tier-0 script made exactly this mistake).
        "passed": None if (v is None or last_step <= 1000) else v > 5e-3,
    }

    g = latest("grad_norms")
    if g is None:
        out["grad_norms"] = {"value": None, "passed": None}
    else:
        present = {k: v for k, v in g.items() if v is not None}
        out["grad_norms"] = {
            "value": present,
            "passed": bool(present) and all(v > 0 for v in present.values()),
        }

    for k, spec in GATE_SPECS.items():
        out[k]["requirement"] = spec
    return out
