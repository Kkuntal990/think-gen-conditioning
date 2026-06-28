"""VLM→WAN connector (Approach B): frozen-VLM hidden states → DiT cross-attn tokens.

Maps the cached multi-layer VLM features ``[B, L, T, d_vlm]`` written by
``scripts/data/extract_vlm_features.py`` to a fixed set of ``N`` conditioning
tokens ``[B, N, d_dit]`` consumed by the WAN DiT's **decoupled cross-attention**
(the DiT-side injection lives in the DiffSynth integration, not here). The VLM
and WAN are frozen; **this module is the main trainable component.**

Pipeline (design doc §5.4, with the conditioning-literature priors):

    per-layer Linear(d_vlm → d_dit)          # calibrate each tapped depth separately
      + layer-embedding + region-embedding   # depth & modality cues (ThinkJEPA two-stream)
      + stage-embedding (v2 two-stage cache) # prefill vs post-gen view cue (prefill-dominant)
      → RMSNorm rescue (Sana: var≈1)         # tame LLM-activation variance → no NaN loss
      → Perceiver resampler (N learned latents, cross+self attention)
      → [B, N, d_dit]

It is shared across all injected DiT blocks (IP-Adapter pattern: compute the
``N`` tokens once; each block keeps its own small k/v projection + zero-init
gate). Defaults match Qwen3-VL-8B-Thinking (d_vlm 4096, 8 tapped layers) → WAN
TI2V-5B (d_dit 3072). The real d_vlm/n_tap are inferred from the cache at train time.
"""

from __future__ import annotations

import torch
from torch import nn

from think_gen.conditioning import TokenRegion


class _ResamplerBlock(nn.Module):
    """One Perceiver block: latents cross-attend to context, then self-attend, then FFN."""

    def __init__(self, dim: int, num_heads: int, ffn_mult: int) -> None:
        super().__init__()
        self.norm_lat = nn.LayerNorm(dim)
        self.norm_ctx = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult), nn.GELU(), nn.Linear(dim * ffn_mult, dim)
        )

    def forward(
        self, latents: torch.Tensor, context: torch.Tensor, key_padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        q = self.norm_lat(latents)
        kv = self.norm_ctx(context)
        latents = latents + self.cross_attn(
            q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False
        )[0]
        s = self.norm_self(latents)
        latents = latents + self.self_attn(s, s, s, need_weights=False)[0]
        latents = latents + self.ff(self.norm_ff(latents))
        return latents


class VLMWanConnector(nn.Module):
    """Frozen-VLM multi-layer features → ``N`` DiT-space conditioning tokens.

    Args:
        d_vlm: VLM hidden size (Qwen3-VL-8B = 4096).
        n_tap_layers: number of tapped layers ``L`` (= ``len(TapConfig.tap_layers)``).
        d_dit: WAN DiT hidden size (TI2V-5B = 3072).
        num_latents: output token budget ``N`` (ablate 64/128/256).
        depth: Perceiver-resampler blocks.
        num_heads: attention heads (must divide ``d_dit``).
        ffn_mult: FFN expansion in each resampler block.
        num_regions: distinct :class:`TokenRegion` codes (image/instruction/think/other).
        num_stages: distinct ``stage_mask`` values (v2 two-stage cache). The mask is
            a bitmask 0..3 — bit0 prefill view, bit1 post-gen view, 3 = shared
            context — so 4 covers every value; index 0 is unused (no column is
            tagged 0). Ignored when ``stage_mask`` is absent (v1 caches).
    """

    def __init__(
        self,
        d_vlm: int = 4096,
        n_tap_layers: int = 8,
        d_dit: int = 3072,
        num_latents: int = 128,
        depth: int = 2,
        num_heads: int = 8,
        ffn_mult: int = 4,
        num_regions: int = len(TokenRegion),
        num_stages: int = 4,
    ) -> None:
        super().__init__()
        if d_dit % num_heads != 0:
            raise ValueError(f"d_dit={d_dit} must be divisible by num_heads={num_heads}")
        self.d_vlm = d_vlm
        self.n_tap_layers = n_tap_layers
        self.d_dit = d_dit
        self.num_latents = num_latents

        # Per-layer projection d_vlm→d_dit, applied as a grouped matmul over L.
        self.proj_w = nn.Parameter(torch.empty(n_tap_layers, d_vlm, d_dit))
        self.proj_b = nn.Parameter(torch.zeros(n_tap_layers, d_dit))
        nn.init.normal_(self.proj_w, std=d_vlm**-0.5)

        # Depth + modality cues, added before normalization (init small so they
        # start as a gentle bias, not a dominant signal).
        self.layer_emb = nn.Parameter(torch.randn(n_tap_layers, d_dit) * 0.02)
        self.region_emb = nn.Embedding(num_regions, d_dit)
        nn.init.normal_(self.region_emb.weight, std=0.02)

        # Two-stage cue (v2 cache): which conditioning view each column belongs to —
        # prefill (bit0), post-gen (bit1), or context shared by both (=3). Gives the
        # resampler an explicit signal to learn the research-backed prefill-dominant
        # weighting and to treat a mid-thought post-gen window differently from a
        # concluded one. Indexed by the raw stage_mask value (0..3); added only when
        # a stage_mask is supplied, so v1 caches are unaffected.
        self.stage_emb = nn.Embedding(num_stages, d_dit)
        nn.init.normal_(self.stage_emb.weight, std=0.02)

        # Sana rescue: RMSNorm to unit variance tames the large decoder-LLM
        # activations that otherwise overflow the cross-attention softmax.
        self.in_norm = nn.RMSNorm(d_dit)

        self.latents = nn.Parameter(torch.randn(num_latents, d_dit) * 0.02)
        self.blocks = nn.ModuleList(
            _ResamplerBlock(d_dit, num_heads, ffn_mult) for _ in range(depth)
        )
        self.out_norm = nn.LayerNorm(d_dit)

    def forward(
        self,
        hidden: torch.Tensor,
        token_region: torch.Tensor,
        stage_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map cached VLM features to conditioning tokens.

        Args:
            hidden: ``[B, L, T, d_vlm]`` tapped hidden states (L == ``n_tap_layers``).
            token_region: ``[B, T]`` integer :class:`TokenRegion` codes per position.
            stage_mask: optional ``[B, T]`` int two-stage bitmask (v2 cache): bit0
                prefill view, bit1 post-gen view, 3 = shared context. When given, a
                learned stage embedding is added so the resampler can weight the
                prefill vs post-gen views (the union of both is stored, so no column
                is dropped). ``None`` for v1 caches → no stage cue added.
            token_mask: optional ``[B, T]`` bool, ``True`` = valid (for padded
                batches, or to ablate a view — e.g. hide post-gen-only columns).
                With DiffSynth's per-GPU batch of 1 this is otherwise unneeded.

        Returns:
            ``[B, num_latents, d_dit]`` conditioning tokens.
        """
        b, layers, t, _ = hidden.shape
        if layers != self.n_tap_layers:
            raise ValueError(f"expected L={self.n_tap_layers} tapped layers, got {layers}")

        x = torch.einsum("bltv,lvd->bltd", hidden, self.proj_w) + self.proj_b[None, :, None, :]
        x = x + self.layer_emb[None, :, None, :]
        x = x + self.region_emb(token_region.long())[:, None, :, :]  # [B,1,T,d] broadcast over L
        if stage_mask is not None:
            x = x + self.stage_emb(stage_mask.long())[:, None, :, :]  # [B,1,T,d] broadcast over L
        x = self.in_norm(x)

        context = x.reshape(b, layers * t, self.d_dit)
        key_padding_mask = None
        if token_mask is not None:
            # MultiheadAttention masks where True; invalid positions, repeated per layer.
            invalid = ~token_mask.bool()
            key_padding_mask = invalid[:, None, :].expand(b, layers, t).reshape(b, layers * t)

        latents = self.latents.unsqueeze(0).expand(b, -1, -1).contiguous()
        for block in self.blocks:
            latents = block(latents, context, key_padding_mask)
        return self.out_norm(latents)


def select_stage_view(
    hidden: torch.Tensor,
    token_region: torch.Tensor,
    stage_mask: torch.Tensor | None,
    view: str = "both",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Slice an (un-batched) v2 cache to a single stage view — the conditioning ablation.

    Operates on the stored tensors (``hidden`` ``[L, T, d]``, ``token_region`` ``[T]``,
    ``stage_mask`` ``[T]``) before the batch dim is added, so the connector simply sees
    a shorter ``T``.

    Args:
        hidden: tapped hidden states ``[L, T, d]``.
        token_region: per-column region codes ``[T]``.
        stage_mask: v2 bitmask ``[T]`` (bit0 prefill, bit1 post-gen, 3 shared context);
            ``None`` for a v1 cache.
        view: ``"both"`` keeps every stored column (prefill ∪ post-gen); ``"prefill"``
            keeps only the prefill view (``stage_mask & 1`` = image+instruction+first-K
            think — ThinkJEPA-style, dropping the last-M post-gen window).

    Returns:
        ``(hidden, token_region, stage_mask)`` sliced to the requested view. ``"both"``
        (or a missing ``stage_mask``) returns the inputs unchanged.

    Raises:
        ValueError: on an unknown ``view``.
    """
    if view == "both" or stage_mask is None:
        return hidden, token_region, stage_mask
    if view != "prefill":
        raise ValueError(f"unknown view {view!r} (expected 'both' or 'prefill')")
    keep = (stage_mask.to(torch.int64) & 1) > 0  # prefill view = image+instr+first-K think
    return (
        hidden[:, keep, :].contiguous(),
        token_region[keep].contiguous(),
        stage_mask[keep].contiguous(),
    )
