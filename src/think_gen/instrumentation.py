"""Hard health metrics for the VLM-conditioning pathway (owner-mandated gate set).

Every metric maps to a measured failure signature of the 2026-06 run
(``docs/vlm-conditioning-rca.md``); a run may only graduate to a long 4xA100
training if ALL gates pass on a short instrumented probe:

  connector_between_clip_cos  trained run collapsed to 1.0000 (0.944 at init)
  within_clip_token_cos       the 128 latents degenerated to ONE token (1.0000)
  dose_ratio     (MONITOR-ONLY, not a pass/fail gate — owner: observe, don't kill
                              on a high dose) ||vlm_out|| / ||text_out|| per block.
                              Captured EVERY step and summarised per flush as a
                              distribution (``dose_detail``): per-block temporal
                              p50/p95, per-timestep-bin p50/p95 (dose depends
                              strongly on the diffusion t), and spatial per-latent
                              p50/p95 — because ``dose_ratio_mean`` alone hid a
                              0.54 spike at step 200 (E0b) with unknown block/t
                              provenance.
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


def effective_rank(x: torch.Tensor) -> float:
    """RankMe effective rank of ``x`` ``[N, d]``: exp(entropy of the singular-value
    energy distribution). 1.0 = rank-1 (all tokens on one direction), up to
    min(N, d) for isotropic tokens. NaN when fewer than 2 rows."""
    if x.shape[0] < 2:
        return float("nan")
    energy = torch.linalg.svdvals(x.float()).square()
    probs = energy / energy.sum().clamp_min(1e-20)
    return float(torch.exp(-(probs * probs.clamp_min(1e-20).log()).sum()))


def _percentiles(values: list[float], ps: list[float]) -> list[float]:
    """Linear-interpolated percentiles of ``values`` (pure Python, no numpy).

    ``ps`` are in 0-100. Returns one value per ``p``; on an empty list returns
    NaNs so callers can round without special-casing.
    """
    if not values:
        return [float("nan")] * len(ps)
    s = sorted(values)
    n = len(s)
    out: list[float] = []
    for p in ps:
        if n == 1:
            out.append(s[0])
            continue
        r = p / 100.0 * (n - 1)
        lo = int(r)
        hi = min(lo + 1, n - 1)
        out.append(s[lo] + (s[hi] - s[lo]) * (r - lo))
    return out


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
        n_tbins: int = 5,
    ) -> None:
        self.every = max(1, every)
        self.util_every = max(1, util_every)
        self.n_tbins = max(1, n_tbins)
        self.path = os.path.join(out_dir, METRICS_FILENAME)
        os.makedirs(out_dir, exist_ok=True)
        self._step = 0
        self._clip_means: deque[torch.Tensor] = deque(maxlen=buffer_size)
        self._pending: dict[str, Any] = {}
        self._branch: dict[int, dict[str, float]] = {}
        # Per-block dose SAMPLES accumulated EVERY forward since the last flush:
        # each is (timestep, dose, tok_p50, tok_p95, scale). Summarised into
        # percentiles/timestep-bins on the next measure step, then cleared.
        self._dose_samples: dict[int, list[tuple]] = {}
        # True only during the real DiT forward (set by the patched model_fn), so
        # the branch records ONE sample per step and the gradient-checkpoint
        # recompute + the null-plan counterfactual forward are excluded.
        self._in_forward = False
        # Honored by the patched model_fn (wan_patch): when True it skips ALL monitor
        # side effects (no dose, no utilization counterfactual, no tick) so an
        # externally-driven extra forward can't advance the step counter or pollute
        # the surrounding training step's metrics. Currently no probe sets it; the
        # guard is kept for any future aux forward.
        self._suspended = False
        # True to force the plan off for the probe's null-plan forward: model_fn
        # stashes None instead of the cached features, WITHOUT removing the key
        # from the data dict (DiffSynth's parse_extra_inputs indexes data[
        # "vlm_feature"] and would KeyError if it were popped).
        self._null_plan = False
        # Per-(T,I,P) condition-dropout cell counts since the last flush (S2 §2), so
        # the collapse metrics can be stratified by which conditions were present.
        self._dropout_cells: dict[str, int] = {}
        # The (keep_text, keep_image, keep_plan) dropout cell active in the CURRENT
        # forward, set by the caller (model_fn) via :meth:`set_current_cell` so
        # :meth:`record_branch` can attribute each dose sample to it. None (the
        # default) means NO stratification: ``dose_by_cell`` is omitted from the
        # record, so a run that never sets a cell is byte-for-byte identical to before.
        self._current_cell: str | None = None
        # cell_key -> list of dose_ratio samples since the last flush (only populated
        # while a current cell is set); summarised into ``dose_by_cell`` on tick.
        self._dose_by_cell: dict[str, list[float]] = {}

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
        # Centered variant + effective rank (2026-07-15 collapse forensics): the raw
        # pairwise cosine is inflated by any direction shared across the N tokens
        # (it read 0.996 at init from the shared-context cone), so also measure the
        # residual structure after removing the per-clip token mean, and the RankMe
        # effective rank of the raw token matrix (1.0 = genuine rank-1 collapse).
        self._pending["within_clip_token_cos_centered"] = round(
            pairwise_cos_mean(tok - tok.mean(dim=0, keepdim=True)), 4
        )
        self._pending["connector_token_effrank"] = round(effective_rank(tok), 2)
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
        timestep: float | None = None,
        tok_p50: float | None = None,
        tok_p95: float | None = None,
    ) -> None:
        """Record one injected block's dose stats (called from the branch forward).

        ``text_out_norm``/``vlm_out_norm`` are the actual residual contributions
        (post-projection, ``scale`` already applied to the VLM side), so
        ``dose_ratio`` is the true share the VLM branch adds to the block output.
        ``raw_ratio`` = ‖attn_vlm‖/‖attn_text‖ pre-projection (the 76-364× the dead
        run showed) is kept for provenance.

        ``timestep`` is the diffusion t of this forward (dose varies strongly with
        it); ``tok_p50``/``tok_p95`` are the spatial per-latent dose percentiles
        within this forward (a few latents can carry a huge dose while the mean
        stays small). ``_branch`` keeps the LATEST per-block snapshot (back-compat:
        ``blocks`` + ``dose_ratio_mean``); ``_dose_samples`` accumulates the full
        window for the :meth:`_summarize_dose` distribution.
        """
        dose = vlm_out_norm / max(text_out_norm, 1e-9)
        self._branch[idx] = {
            "dose_ratio": round(dose, 6),
            "raw_ratio": round(raw_ratio, 4),
            "scale": round(scale, 6),
        }
        self._dose_samples.setdefault(idx, []).append((timestep, dose, tok_p50, tok_p95, scale))
        if self._current_cell is not None:
            self._dose_by_cell.setdefault(self._current_cell, []).append(dose)

    def record_utilization(self, rel_diff: float) -> None:
        """Record ``||v(text,plan) - v(text,null)|| / ||v(text,plan)||`` (plan_util).

        Necessary-but-not-sufficient: the output CHANGES with the plan, but a
        random branch also changes it (it does not prove the change is useful).
        """
        self._pending["utilization"] = round(rel_diff, 6)

    def record_anchor(self, last: dict | None) -> None:
        """Record the anchor-loss component values (S2 Fix A) for this measure step."""
        if last:
            self._pending["anchor"] = {k: round(float(v), 6) for k, v in last.items()}

    def record_dropout_cell(self, cell: tuple) -> None:
        """Tally one sample's ``(keep_text, keep_image, keep_plan)`` dropout cell."""
        key = "".join(str(int(x)) for x in cell)
        self._dropout_cells[key] = self._dropout_cells.get(key, 0) + 1

    def set_current_cell(self, cell: tuple | None) -> None:
        """Set the ``(keep_text, keep_image, keep_plan)`` dropout cell of the CURRENT
        forward, so :meth:`record_branch` can attribute its dose sample to that cell.

        The caller (the patched ``model_fn``) sets this once per forward; pass ``None``
        to clear it. When it is never set, dose stratification is a pure no-op and
        ``dose_by_cell`` is omitted from the record (byte-for-byte back-compat).
        """
        self._current_cell = None if cell is None else "".join(str(int(x)) for x in cell)

    def record_run_config(self, cfg: dict) -> None:
        """Append a standalone ``{"step", "run_config"}`` record to the metrics file.

        Call once at run start to durably self-document the run's key settings
        (dropout table, reasoning_only, train mode, ...) inside its own
        ``conditioning_metrics.jsonl``, so the metrics file is fully interpretable on
        its own. Written immediately (like :meth:`flush_now`), independent of the
        measure cadence; does not touch ``_pending`` or advance the step, so it is
        safe to call once (or more) at any point.
        """
        rec = {"step": self._step, "run_config": cfg}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def flush_now(self) -> None:
        """Persist the current ``_pending`` immediately and clear it.

        For any out-of-band value recorded into ``_pending`` AFTER the step's own
        ``tick`` already flushed: writes a small standalone record tagged
        ``probe=True`` so the value is durable without waiting for the next measure
        step; the next ``tick`` is unaffected.
        """
        if not self._pending:
            return
        rec = {"step": self._step, "probe": True, **self._pending}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self._pending = {}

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
    def _summarize_dose(self) -> tuple[dict[str, Any], float, float | None, float | None]:
        """Reduce the window's per-forward dose samples into a per-block distribution.

        For each injected block: temporal p50/p95 (over the steps in the window),
        the spatial per-latent p50/p95 (worst-forward tail), and — binned by the
        diffusion timestep — per-t-bin p50/p95, so a dose spike can be localised to
        a block AND a noise level. Returns ``(detail, dose_p95_max, t_lo, t_hi)``.
        """
        detail: dict[str, Any] = {}
        p95_max = 0.0
        all_t: list[float] = []
        for idx, samples in sorted(self._dose_samples.items()):
            ts = [s[0] for s in samples]
            doses = [s[1] for s in samples]
            tok_p95s = [s[3] for s in samples if s[3] is not None]
            tok_p50s = [s[2] for s in samples if s[2] is not None]
            d50, d95 = _percentiles(doses, [50.0, 95.0])
            entry: dict[str, Any] = {
                "n": len(samples),
                "dose_p50": round(d50, 6),
                "dose_p95": round(d95, 6),
                "dose_mean": round(sum(doses) / len(doses), 6),
            }
            p95_max = max(p95_max, d95)
            if tok_p95s:  # spatial: median latent + worst single-latent spike
                entry["tok_p50"] = round(_percentiles(tok_p50s, [50.0])[0], 6)
                entry["tok_p95_max"] = round(max(tok_p95s), 6)
                p95_max = max(p95_max, max(tok_p95s))
            valid = [(t, d) for t, d in zip(ts, doses) if t is not None and t == t]
            if valid:
                tvals = [t for t, _ in valid]
                all_t.extend(tvals)
                tmin, tmax = min(tvals), max(tvals)
                width = (tmax - tmin) or 1.0
                nb = self.n_tbins
                buckets: list[list[float]] = [[] for _ in range(nb)]
                for t, d in valid:
                    bi = min(nb - 1, int((t - tmin) / width * nb))
                    buckets[bi].append(d)
                tbins = []
                for bi, bucket in enumerate(buckets):
                    if not bucket:
                        continue
                    bp50, bp95 = _percentiles(bucket, [50.0, 95.0])
                    tbins.append(
                        {
                            "t_lo": round(tmin + bi * width / nb, 1),
                            "t_hi": round(tmin + (bi + 1) * width / nb, 1),
                            "n": len(bucket),
                            "p50": round(bp50, 6),
                            "p95": round(bp95, 6),
                        }
                    )
                entry["tbins"] = tbins
            detail[str(idx)] = entry
        t_lo = min(all_t) if all_t else None
        t_hi = max(all_t) if all_t else None
        return detail, round(p95_max, 6), t_lo, t_hi

    def _summarize_dose_by_cell(self) -> dict[str, dict[str, Any]]:
        """Reduce the window's dose samples grouped by active dropout cell into
        per-cell ``{n, p50, p95}`` — attributing dose to which conditions
        (text/image/plan) were present that forward. Empty when no cell was set."""
        out: dict[str, dict[str, Any]] = {}
        for cell, doses in sorted(self._dose_by_cell.items()):
            p50, p95 = _percentiles(doses, [50.0, 95.0])
            out[cell] = {"n": len(doses), "p50": round(p50, 6), "p95": round(p95, 6)}
        return out

    def tick(self) -> None:
        """Advance one training step; flush a JSONL record on measure steps."""
        # Fold hook-captured grad norms (E0b path) into the pending record, unless
        # record_grad_groups already set them (overfit harness / exact path).
        hook_grads = getattr(self, "_hook_groups", None)
        if self.measuring and hook_grads and "grad_norms" not in self._pending:
            self._pending["grad_norms"] = {k: round(v, 8) for k, v in hook_grads.items() if v > 0}
        if hook_grads is not None:
            self._hook_groups = {}  # reset each step (norms are per-backward)
        if self.measuring and (
            self._pending or self._branch or self._dose_samples or self._dropout_cells
        ):
            rec: dict[str, Any] = {"step": self._step, **self._pending}
            if self._dropout_cells:
                rec["dropout_cells"] = dict(sorted(self._dropout_cells.items()))
            if self._branch:
                rec["blocks"] = {str(k): v for k, v in sorted(self._branch.items())}
                doses = [v["dose_ratio"] for v in self._branch.values()]
                scales = [abs(v["scale"]) for v in self._branch.values()]
                rec["dose_ratio_mean"] = round(sum(doses) / len(doses), 6)
                rec["branch_scale_mean"] = round(sum(scales) / len(scales), 6)
                rec["branch_scale_max"] = round(max(scales), 6)
            if self._dose_samples:  # per-block × per-timestep distribution
                detail, p95_max, t_lo, t_hi = self._summarize_dose()
                rec["dose_detail"] = detail
                rec["dose_p95_max"] = p95_max
                if t_lo is not None:
                    rec["dose_t_range"] = [round(t_lo, 2), round(t_hi, 2)]
            if self._dose_by_cell:  # per-dropout-cell dose stratification (no-op if unset)
                rec["dose_by_cell"] = self._summarize_dose_by_cell()
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(
                "[cond-metrics] step=%d between_cos=%s within_cos=%s "
                "within_cos_centered=%s effrank=%s dose_mean=%s "
                "dose_p95max=%s scale_max=%s util=%s",
                self._step,
                rec.get("connector_between_clip_cos"),
                rec.get("within_clip_token_cos"),
                rec.get("within_clip_token_cos_centered"),
                rec.get("connector_token_effrank"),
                rec.get("dose_ratio_mean"),
                rec.get("dose_p95_max"),
                rec.get("branch_scale_max"),
                rec.get("utilization"),
            )
            self._pending = {}
            self._branch = {}
            self._dose_samples = {}
            self._dropout_cells = {}
            self._dose_by_cell = {}
        self._step += 1


# --------------------------------------------------------------------------- #
# Gate evaluation (shared by check_gates.py and tests)
# --------------------------------------------------------------------------- #
#
# Two profiles, per the triage funnel (docs/vlm-conditioning-rca.md):
#   "kill"   — the pre-5k E0 200-500-step plumbing check. Only rejects BROKEN
#              plumbing (zero grads, immediate collapse). Loose on liveness (the
#              branch has barely trained yet). Dose is observed, never a kill reason.
#   "triage" — the 5k winner rule. The branch must be LIVE, STABLE, NON-COLLAPSED
#              and UTILIZED: input-sensitive connector and rising plan_util. Dose is
#              MONITORED (its per-block × per-timestep distribution), not gated.

# step after which a "must be rising/live" gate starts being enforced
_WARMUP = {"branch_scale_max": 1000, "utilization": 2000}


def _spec(profile: str) -> dict[str, tuple]:
    """Return ``{gate: (requirement_str, predicate(value)->bool)}`` for a profile."""
    if profile == "kill":
        return {
            # reject only if the connector output is already collapsed
            "connector_between_clip_cos": ("< 0.99 (reject collapse)", lambda v: v < 0.99),
            "within_clip_token_cos": ("< 0.999", lambda v: v < 0.999),
            # dose is OBSERVED, not gated (owner: monitor, don't kill on a high dose);
            # the per-block × per-timestep distribution is in dose_detail / dose_p95_max
            "dose_ratio_mean": ("monitor only (observed, not gated)", None),
            "branch_scale_max": ("> 0 (moving off init)", lambda v: v > 0),
            # the headline plumbing check: the dead run's was exactly 0.0
            "grad_norms": ("connector + branch groups all > 0", None),
        }
    if profile == "triage":
        return {
            "connector_between_clip_cos": ("< 0.98 & not stuck", lambda v: v < 0.98),
            "within_clip_token_cos": ("< 0.995", lambda v: v < 0.995),
            # dose is OBSERVED, not gated (owner: monitor, don't kill on a high dose).
            # Liveness/utility is decided by utilization below; dose magnitude/where/
            # when is tracked in dose_detail / dose_p95_max.
            "dose_ratio_mean": ("monitor only (observed, not gated)", None),
            "utilization": ("> 1e-2 after 2k (plan_util rising)", lambda v: v > 1e-2),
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
        elif predicate is None:  # monitor-only: value reported, never contributes to GO/NO-GO
            out[gate] = {"value": latest(gate), "passed": None}
        else:
            v = latest(gate)
            too_early = last_step <= _WARMUP.get(gate, 0)
            out[gate] = {
                "value": v,
                "passed": None if (v is None or too_early) else bool(predicate(v)),
            }
        out[gate]["requirement"] = requirement
    return out
