"""Runtime monkey-patch: inject VLM conditioning into a frozen WAN TI2V-5B DiT.

Approach A (no DiffSynth fork). DiffSynth's training AND inference both route the
DiT through ``pipe.model_fn`` (``model_fn_wan_video``), which *reimplements* the
forward — it calls ``dit.patchify`` and iterates ``dit.blocks`` directly rather
than ``dit.forward`` (verified at ``a205acb`` wan_video.py:1412/1540). So the
two seams are:

1. **Per-block** — wrap the ``cross_attn`` of the first ``inject_layers`` DiT
   blocks with :class:`DecoupledVLMCrossAttn`: a second cross-attention branch
   over the connector's VLM tokens, **summed pre-``o`` with a zero-init gate** so
   the patched DiT is *bit-identical to the baseline at init* (the gate then
   opens). This works because ``model_fn`` calls ``block(...)`` normally.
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

# DiffSynth column key (metadata.csv) → loaded by LoadTorchPickle → arrives in
# model_fn kwargs under this name (see scripts/train wiring).
DEFAULT_FEATURE_KEY = "vlm_feature"


class DecoupledVLMCrossAttn(nn.Module):
    """Wrap a WAN ``CrossAttention`` with a gated, decoupled VLM-token branch.

    The wrapped ``orig`` must expose the WAN ``CrossAttention`` interface:
    ``dim``, ``num_heads``, ``has_image_input``, ``q``, ``k``, ``v``, ``o``,
    ``norm_q``, ``norm_k``, and a callable ``attn(q, k, v)``. The original is left
    untouched and still owns the umT5 text path; we add only the VLM branch,
    sharing the text path's ``q``/``norm_q``/``o``/``attn`` (exactly how WAN's
    native ``has_image_input`` branch adds only ``k_img``/``v_img``).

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
        self.gate = nn.Parameter(torch.zeros(1))  # zero-init → patched == baseline at init
        self.vlm_tokens: torch.Tensor | None = None
        self.monitor = None  # ConditioningMonitor (main rank only); plain attr, not a submodule
        self.block_index: int = -1  # set by attach_vlm_branches (for metric labelling)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        orig = self.orig
        if self.vlm_tokens is None or getattr(orig, "has_image_input", False):
            return orig(x, y)
        q = orig.norm_q(orig.q(x))
        k = orig.norm_k(orig.k(y))
        v = orig.v(y)
        attn_text = orig.attn(q, k, v)
        tokens = self.vlm_tokens
        if tokens.shape[0] == 1 and q.shape[0] > 1:
            # Training is batch-1; inference may batch CFG (cond+uncond) into [2,…].
            # Broadcast the single-clip VLM tokens to the denoising batch. (Identity
            # when q is batch-1, so training behaviour is unchanged.)
            tokens = tokens.expand(q.shape[0], -1, -1)
        k_vlm = self.norm_k_vlm(self.k_vlm(tokens))
        v_vlm = self.v_vlm(tokens)
        attn_vlm = orig.attn(q, k_vlm, v_vlm)
        if self.monitor is not None and self.monitor.measuring:
            self.monitor.record_branch(
                self.block_index,
                float(attn_text.detach().norm()),
                float(attn_vlm.detach().norm()),
                float(self.gate.detach().abs().mean()),
            )
        return orig.o(attn_text + self.gate * attn_vlm)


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
        if hidden is None or token_region is None:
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
        if tokens is not None and self.monitor is not None and self.monitor.measuring:
            self.monitor.record_connector(tokens)
        for branch in self.branches:
            branch.vlm_tokens = tokens
        return tokens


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
        has_feat = _stash(feat)
        out = orig_model_fn(*args, **kwargs)
        if monitor is not None and monitor.util_due and has_feat and torch.is_tensor(out):
            # Utilization counterfactual: same inputs, features nulled. One extra
            # no-grad forward; then RE-STASH the real features so the gradient-
            # checkpointing recompute in backward sees the same tokens as forward.
            with torch.no_grad():
                conditioner.set_features(None, None)
                out_null = orig_model_fn(*args, **kwargs)
            _stash(feat)
            ref = out.detach()
            monitor.record_utilization(float((ref - out_null).norm() / ref.norm().clamp_min(1e-9)))
        if monitor is not None:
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
            or name.endswith(".cross_attn.gate")
        )
        if is_connector or is_branch:
            p.requires_grad_(True)
            trainable.append(name)
    return trainable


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
