"""Runtime monkey-patch: inject VLM conditioning into a frozen WAN TI2V-5B DiT.

Approach A (no DiffSynth fork). DiffSynth's training AND inference both route the
DiT through ``pipe.model_fn`` (``model_fn_wan_video``), which *reimplements* the
forward — it calls ``dit.patchify`` and iterates ``dit.blocks`` directly rather
than ``dit.forward`` (verified at ``a205acb`` wan_video.py:1412/1540). So the
two seams are:

1. **Per-block** — wrap the ``cross_attn`` of the first ``inject_layers`` DiT
   blocks with :class:`DecoupledVLMCrossAttn`: a second cross-attention branch
   over the connector's VLM tokens, added through a **separate zero-init
   ``out_vlm`` projection** (v2 plumbing) so the patched DiT is *bit-identical to
   the baseline at init* while still passing dense upstream gradients. This works
   because ``model_fn`` calls ``block(...)`` normally.
2. **Per-step** — wrap ``pipe.model_fn`` to pop the cached VLM features from
   kwargs, run the connector once, and **stash** the tokens on each injected
   branch (DiffSynth's own ``self.merged_audio_emb`` injection idiom).

Gradient-checkpointing note: blocks re-run during ``backward`` (wan_video.py:1562
``gradient_checkpoint_forward``), so the stash is **set-and-overwritten, never
cleared in a ``finally``** — clearing would make the recomputed forward see
``None``. Each ``model_fn`` call sets the correct tokens (or ``None``) up front.

Imports only ``torch`` (+ our connector); operates on a duck-typed WAN pipeline,
so it neither imports nor forks DiffSynth and is unit-testable against stubs.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from think_gen.connector import VLMWanConnector
from think_gen.plan_cfg import PlanCFGDriftError

# DiffSynth column key (metadata.csv) → loaded by LoadTorchPickle → arrives in
# model_fn kwargs under this name (see scripts/train wiring).
DEFAULT_FEATURE_KEY = "vlm_feature"


class DecoupledVLMCrossAttn(nn.Module):
    """Wrap a WAN ``CrossAttention`` with a decoupled VLM-token branch (v2 plumbing).

    The wrapped ``orig`` must expose the WAN ``CrossAttention`` interface:
    ``dim``, ``num_heads``, ``has_image_input``, ``q``, ``k``, ``v``, ``o``,
    ``norm_q``, ``norm_k``, and a callable ``attn(q, k, v)``. The original is left
    untouched and still owns the umT5 text path (its ``q``/``norm_q``/``o``/``attn``
    are shared). We add a second cross-attention over the connector's VLM tokens.

    v2 plumbing (2026-07-09, ``docs/vlm-conditioning-rca.md`` — replaces the failed
    scalar zero-init gate, which starved every upstream gradient because a single
    scalar's gradient is a cancelling inner product):

    * ``k_vlm``/``v_vlm`` are **warm-started from the text ``k``/``v``** (IP-Adapter):
      the frozen queries already know how to read that key geometry.
    * a **separate ``out_vlm`` output projection, zero-initialised** (weight AND
      bias), gives identity-at-init (patched == measured baseline) AND dense
      per-weight gradients: ``dL/d out_vlm = (scale ⊙ g_out) ⊗ attn_vlm^T`` is a
      full matrix of independent, non-cancelling entries, so it moves off zero at
      step 1 (upstream then flows from step 2 — a one-step warmup, not a deadlock).
    * a **per-channel LayerScale ``scale`` init 0.01** (CaiT: per-channel ≫ scalar;
      SANA's ~0.01 dose) is the learnable, monitorable dose knob.

    :attr:`vlm_tokens` (``[B, N, dim]``) is stashed per step by
    :class:`VLMConditioner`; ``None`` falls back to the untouched original.
    """

    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        self.orig = orig
        dim = orig.dim
        self.num_heads = orig.num_heads
        self.k_vlm = nn.Linear(dim, dim)
        self.v_vlm = nn.Linear(dim, dim)
        self.norm_k_vlm = nn.RMSNorm(dim)
        self.out_vlm = nn.Linear(dim, dim)  # zero-init below → identity at init
        self.scale = nn.Parameter(torch.full((dim,), 0.01))  # per-channel LayerScale dose
        self._warm_start_and_zero_init()
        self.vlm_tokens: torch.Tensor | None = None
        # Legacy CFG compat: [1,N,d] tokens silently broadcast to a batched query
        # (how the plan leaks into a batched cond+uncond pass). Nested plan-CFG
        # eval sets this False so any batched plan-on pass fails loudly instead.
        self.allow_broadcast: bool = True
        self.monitor = None  # ConditioningMonitor (main rank only); plain attr, not a submodule
        self.block_index: int = -1  # set by attach_vlm_branches (for metric labelling)
        self.timestep: float | None = None  # diffusion t of the current forward (set by model_fn)

    def _warm_start_and_zero_init(self) -> None:
        """Copy text k/v into k_vlm/v_vlm; zero out_vlm (weight + bias)."""
        orig = self.orig
        with torch.no_grad():
            for src, dst in ((orig.k, self.k_vlm), (orig.v, self.v_vlm)):
                if hasattr(src, "weight") and src.weight.shape == dst.weight.shape:
                    dst.weight.copy_(src.weight)
                if getattr(src, "bias", None) is not None and dst.bias is not None:
                    dst.bias.copy_(src.bias)
            self.out_vlm.weight.zero_()
            if self.out_vlm.bias is not None:
                self.out_vlm.bias.zero_()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        orig = self.orig
        if self.vlm_tokens is None or getattr(orig, "has_image_input", False):
            return orig(x, y)
        q = orig.norm_q(orig.q(x))
        k = orig.norm_k(orig.k(y))
        v = orig.v(y)
        attn_text = orig.attn(q, k, v)
        text_out = orig.o(attn_text)
        tokens = self.vlm_tokens
        if tokens.shape[0] == 1 and q.shape[0] > 1:
            # Training is batch-1; inference may batch CFG (cond+uncond) into [2,…].
            # Broadcast the single-clip VLM tokens to the denoising batch. (Identity
            # when q is batch-1, so training behaviour is unchanged.)
            if not self.allow_broadcast:
                raise PlanCFGDriftError(
                    f"refusing to broadcast [1,N,d] VLM tokens to a batch-{q.shape[0]} "
                    "query: nested plan-CFG runs plan-on passes strictly at batch 1; a "
                    "batched pass (cfg_merge?) would leak the plan into the CFG uncond "
                    "row. Use --plan-cfg legacy for the old broadcast behaviour."
                )
            tokens = tokens.expand(q.shape[0], -1, -1)
        k_vlm = self.norm_k_vlm(self.k_vlm(tokens))
        v_vlm = self.v_vlm(tokens)
        attn_vlm = orig.attn(q, k_vlm, v_vlm)
        vlm_out = self.scale * self.out_vlm(attn_vlm)  # per-channel dose; zero at init
        mon = self.monitor
        if mon is not None and getattr(mon, "_in_forward", False):
            # dose = actual residual contribution ratio (post-projection), the metric
            # that matters — recorded EVERY forward (excludes the grad-ckpt recompute
            # via _in_forward) so the flush can build a per-timestep distribution.
            to = text_out.detach().float()
            vo = vlm_out.detach().float()
            tn = to.norm(dim=-1)  # per-latent norms [B, S]
            vn = vo.norm(dim=-1)
            # Frobenius norm = sqrt(sum of per-latent norm^2) — reuse tn/vn, no 2nd pass.
            av = attn_vlm.detach().float().norm()
            at = attn_text.detach().float().norm().clamp_min(1e-9)
            stats = [
                tn.flatten().pow(2).sum().sqrt(),
                vn.flatten().pow(2).sum().sqrt(),
                self.scale.detach().abs().mean(),
                av / at,
            ]
            spatial = mon.measuring  # per-latent quantiles only on flush steps (has a sort)
            if spatial:
                ratio = (vn / tn.clamp_min(1e-9)).flatten()
                stats += list(torch.quantile(ratio, ratio.new_tensor([0.5, 0.95])).unbind())
            vals = torch.stack(stats).tolist()  # single host sync per block per step
            self.monitor.record_branch(
                self.block_index,
                vals[0],
                vals[1],
                vals[2],
                raw_ratio=vals[3],
                timestep=self.timestep,
                tok_p50=vals[4] if spatial else None,
                tok_p95=vals[5] if spatial else None,
            )
        return text_out + vlm_out


def default_inject_layers(num_blocks: int, fraction: float = 1.0 / 3.0) -> list[int]:
    """First ``fraction`` of blocks (REPA/AC3D: inject reasoning early). ≥1 block."""
    return list(range(max(1, round(num_blocks * fraction))))


def attach_vlm_branches(dit: nn.Module, inject_layers: list[int]) -> list[DecoupledVLMCrossAttn]:
    """Replace ``dit.blocks[i].cross_attn`` with a gated branch for each ``i``; idempotent."""
    branches: list[DecoupledVLMCrossAttn] = []
    for i in inject_layers:
        block = dit.blocks[i]
        if not isinstance(block.cross_attn, DecoupledVLMCrossAttn):
            block.cross_attn = DecoupledVLMCrossAttn(block.cross_attn)
        block.cross_attn.block_index = i
        branches.append(block.cross_attn)
    return branches


class VLMConditioner(nn.Module):
    """Owns the connector; computes VLM tokens and stashes them on the DiT branches.

    The branches live inside the DiT (their params register under ``dit.*``), so
    we keep them as a plain attribute (not a submodule) to avoid double-counting.
    """

    def __init__(self, connector: VLMWanConnector, branches: list[DecoupledVLMCrossAttn]) -> None:
        super().__init__()
        self.connector = connector
        self.branches = branches  # plain list: params already registered under the DiT
        self.monitor = None  # ConditioningMonitor (main rank only); shared with branches
        self.disabled = False  # no-VLM control: force tokens=None while KEEPING the
        # vlm_feature kwarg present (deleting it breaks DiffSynth's parse_extra_inputs)
        # S2 Fix A: an optional AnchorLosses module (registered as a submodule so its
        # head params move with the pipe and are optimized/checkpointed). When set, an
        # anchor loss is computed on the connector output every REAL training forward
        # (grad enabled, features present, monitor not suspended), stashed here, and
        # popped+added to the flow-matching loss by wrap_forward_with_aux — compute
        # once, add once. Runs on EVERY rank (ZeRO-2 replicates params).
        self.anchor: Any = None  # AnchorLosses | None (duck-typed: has .compute/.last)
        self._aux_loss: torch.Tensor | None = None
        self._anchor_step = 0  # local step counter (one aux compute per training step)

    def pop_aux_loss(self) -> torch.Tensor | None:
        """Return the stashed anchor loss and clear it (compute-once, add-once)."""
        aux = self._aux_loss
        self._aux_loss = None
        return aux

    def set_features(
        self,
        hidden: torch.Tensor | None,
        token_region: torch.Tensor | None,
        stage_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run the connector and stash tokens on every injected branch (or clear with ``None``).

        Accepts un-batched cache tensors (``hidden`` ``[L,T,d]``, ``token_region``
        ``[T]``, optional v2 ``stage_mask`` ``[T]``) — DiffSynth's collate yields a
        single sample with no batch dim — and adds the batch dim here.
        """
        if self.disabled or hidden is None or token_region is None:
            tokens = None
        else:
            if hidden.dim() == 3:
                hidden = hidden.unsqueeze(0)
            if token_region.dim() == 1:
                token_region = token_region.unsqueeze(0)
            if stage_mask is not None and stage_mask.dim() == 1:
                stage_mask = stage_mask.unsqueeze(0)
            if token_mask is not None and token_mask.dim() == 1:
                token_mask = token_mask.unsqueeze(0)
            tokens = self.connector(hidden, token_region, stage_mask, token_mask)
            self._maybe_compute_aux(tokens, hidden, token_region)
        if tokens is not None and self.monitor is not None and self.monitor.measuring:
            self.monitor.record_connector(tokens)
        for branch in self.branches:
            branch.vlm_tokens = tokens
        return tokens

    def _maybe_compute_aux(
        self,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        token_region: torch.Tensor | None = None,
    ) -> None:
        """Compute + stash the anchor (aux) loss on the connector output (S2 Fix A).

        Only on a REAL training forward: ``self.anchor`` is set, grad is enabled and
        the connector output requires grad, the monitor is not suspended (text-rescue
        probe), and no aux value is already stashed for this step (the utilization
        counterfactual RE-STASHES features under grad — this guard makes the compute
        happen exactly once per step). The target is the clip's pooled centered VLM
        feature (frozen); ``token_region`` is threaded through so a reasoning-only
        connector pools the target over reasoning tokens only (matched to its input).
        Attaching here — outside the checkpointed ``dit.blocks`` — avoids the
        grad-checkpointing trap that would silently zero a per-block loss.
        """
        if self.anchor is None or self._aux_loss is not None:
            return
        if not (torch.is_grad_enabled() and getattr(tokens, "requires_grad", False)):
            return
        if self.monitor is not None and getattr(self.monitor, "_suspended", False):
            return
        assert tokens.requires_grad, (
            "connector output must require grad when the anchor loss is active "
            "(grad-checkpointing attach-point check)"
        )
        target = self.connector.pooled_input_target(hidden, token_region).detach()
        self._aux_loss = self.anchor.compute(tokens, target, self._anchor_step)
        self._anchor_step += 1
        if self.monitor is not None and self.monitor.measuring:
            self.monitor.record_anchor(getattr(self.anchor, "last", None))


def _extract_timestep(kwargs: dict[str, Any]) -> float | None:
    """Best-effort scalar diffusion timestep from ``model_fn`` kwargs (for dose bins).

    DiffSynth's training routes ``model_fn_wan_video`` with a ``timestep`` kwarg;
    we read the first element (training is batch-1). Returns ``None`` if absent
    (dose then falls back to a single un-binned distribution) — never raises.
    """
    for key in ("timestep", "timesteps", "t"):
        v = kwargs.get(key)
        if v is None:
            continue
        try:
            if torch.is_tensor(v):
                return float(v.detach().flatten()[0].item())
            return float(v)
        except Exception:
            return None
    return None


def patch_wan_pipeline(
    pipe: Any,
    connector: VLMWanConnector,
    inject_layers: list[int] | None = None,
    feature_key: str = DEFAULT_FEATURE_KEY,
    monitor: Any = None,
) -> Any:
    """Inject gated VLM cross-attn into ``pipe.dit`` and wrap ``pipe.model_fn``.

    Args:
        pipe: a WAN pipeline with ``.dit`` (``.dim`` + ``.blocks``) and ``.model_fn``.
        connector: trainable connector; its ``d_dit`` must equal ``pipe.dit.dim``.
        inject_layers: block indices (default: first ~1/3).
        feature_key: kwarg name the cached features arrive under (the metadata
            column registered with ``LoadTorchPickle``).
        monitor: optional :class:`think_gen.instrumentation.ConditioningMonitor`
            (main rank only). Wires the six hard gate metrics: branch dose +
            scale, connector output cosines, the null-plan utilization
            counterfactual (one extra no-grad forward every ``util_every``
            steps), and advances the step counter once per ``model_fn`` call.

    Returns:
        The same ``pipe``, patched in place. The conditioner is registered as
        ``pipe.vlm_conditioner`` (so its connector params move with the pipe and
        are visible to freeze/optimizer logic).

    Raises:
        ValueError: on connector/DiT width mismatch or out-of-range layer.
    """
    dit = pipe.dit
    if connector.d_dit != dit.dim:
        raise ValueError(f"connector d_dit={connector.d_dit} != dit.dim={dit.dim}")
    num_blocks = len(dit.blocks)
    if inject_layers is None:
        inject_layers = default_inject_layers(num_blocks)
    if any(i < 0 or i >= num_blocks for i in inject_layers):
        raise ValueError(f"inject_layers {inject_layers} out of range [0,{num_blocks})")

    branches = attach_vlm_branches(dit, inject_layers)
    conditioner = VLMConditioner(connector, branches)
    conditioner.monitor = monitor
    for br in branches:
        br.monitor = monitor
    pipe.vlm_conditioner = conditioner
    pipe.vlm_inject_layers = list(inject_layers)

    orig_model_fn = pipe.model_fn
    pipe._orig_model_fn = orig_model_fn  # exposed so inference can bypass the per-step clear

    def _stash(feat: Any) -> bool:
        """(Re)stash features from the kwarg dict; returns True if features present."""
        if isinstance(feat, dict):
            conditioner.set_features(
                feat.get("hidden"),
                feat.get("token_region"),
                stage_mask=feat.get("stage_mask"),  # v2 two-stage cache; None for v1
                token_mask=feat.get("token_mask"),
            )
            return True
        conditioner.set_features(None, None)  # overwrite (never clear in finally)
        return False

    def model_fn(*args: Any, **kwargs: Any) -> Any:
        feat = kwargs.pop(feature_key, None)
        # Per-sample plan dropout (condition-dropout table §2): the dataset wrapper
        # tags the feature dict with __drop_plan__ but KEEPS its tensors (so
        # DiffSynth's transfer_data_to_device still moves them). Treat it as the same
        # null-plan bypass as the probe below — the branch falls back to baseline.
        if isinstance(feat, dict) and feat.get("__drop_plan__"):
            feat = None
        # Null the plan for the probe's null-plan forward WITHOUT dropping the key
        # upstream (parse_extra_inputs indexes data[feature_key]); the branch then
        # bypasses to baseline exactly as the utilization counterfactual does.
        if monitor is not None and monitor._null_plan:
            feat = None
        has_feat = _stash(feat)  # plan mechanics run always (needed by the probe too)
        # When the monitor is suspended (text-rescue probe) treat it as absent:
        # the branch still applies/bypasses the plan, but NO metric is recorded,
        # NO utilization forward runs, and the step counter does NOT advance.
        active = monitor is not None and not monitor._suspended
        if active:
            t = _extract_timestep(kwargs)  # stash diffusion t for per-timestep dose bins
            for br in conditioner.branches:
                br.timestep = t
            monitor._in_forward = True  # branch records only during THIS forward
        out = orig_model_fn(*args, **kwargs)
        if active:
            monitor._in_forward = False  # exclude the grad-ckpt recompute + null forward
        if active and monitor.util_due and has_feat and torch.is_tensor(out):
            # Utilization counterfactual: same inputs, features nulled. One extra
            # no-grad forward; then RE-STASH the real features so the gradient-
            # checkpointing recompute in backward sees the same tokens as forward.
            with torch.no_grad():
                conditioner.set_features(None, None)
                out_null = orig_model_fn(*args, **kwargs)
            _stash(feat)
            ref = out.detach()
            monitor.record_utilization(float((ref - out_null).norm() / ref.norm().clamp_min(1e-9)))
        if active:
            monitor.tick()
        return out

    pipe.model_fn = model_fn
    return pipe


def set_vlm_conditioning_trainable(module: nn.Module) -> list[str]:
    """Freeze everything except the connector + injected VLM-branch params.

    Run on the pipeline AFTER :func:`patch_wan_pipeline` (and after any DiffSynth
    ``freeze_except``). Returns the names left trainable.
    """
    for p in module.parameters():
        p.requires_grad_(False)
    trainable: list[str] = []
    for name, p in module.named_parameters():
        is_connector = "vlm_conditioner." in name
        is_branch = (
            ".cross_attn.k_vlm" in name
            or ".cross_attn.v_vlm" in name
            or ".cross_attn.norm_k_vlm" in name
            or ".cross_attn.out_vlm" in name
            or name.endswith(".cross_attn.scale")
        )
        if is_connector or is_branch:
            p.requires_grad_(True)
            trainable.append(name)
    return trainable


# Trainable-param name fragments for the VLM branch (connector handled separately).
# Kept in sync with set_vlm_conditioning_trainable / the checkpoint layout.
BRANCH_PARAM_FRAGMENTS = (
    ".cross_attn.k_vlm",
    ".cross_attn.v_vlm",
    ".cross_attn.norm_k_vlm",
    ".cross_attn.out_vlm",
    ".cross_attn.scale",
)


def prime_inference_features(
    pipe: Any,
    hidden: torch.Tensor | None,
    token_region: torch.Tensor | None,
    stage_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Stash one clip's VLM conditioning for INFERENCE (eval-in-the-loop).

    At training the wrapped ``model_fn`` (re)sets the tokens every call from the
    ``vlm_feature`` kwarg. At inference ``pipe(...)`` does not pass that kwarg and
    calls ``model_fn`` once per denoising step, so we instead:

    1. run the connector once and stash the resulting tokens on every branch, and
    2. restore the un-wrapped ``model_fn`` so it does NOT clear the stash between
       steps (the wrapper would overwrite it with ``None``).

    Call once per clip before ``pipe(...)``. The cached ``hidden``/``token_region``
    (and optional v2 ``stage_mask``; un-batched, on any device) are moved to the
    connector's device/dtype here.

    Returns:
        The ``[1, N, d_dit]`` conditioning tokens (or ``None`` if features absent).
    """
    conditioner = pipe.vlm_conditioner
    param = next(conditioner.connector.parameters())
    h = hidden.to(param.device, param.dtype) if hidden is not None else None
    r = token_region.to(param.device) if token_region is not None else None
    s = stage_mask.to(param.device) if stage_mask is not None else None
    tokens = conditioner.set_features(h, r, stage_mask=s)
    if hasattr(pipe, "_orig_model_fn"):
        pipe.model_fn = pipe._orig_model_fn
    return tokens
