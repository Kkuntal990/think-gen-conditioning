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

from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from torch import nn

from think_gen.conditioning import TokenRegion, reasoning_token_mask


def iter_cache_hidden(cache_root: Path, limit: int) -> Iterator[torch.Tensor]:
    """Stream ``hidden`` ``[L, T, d_vlm]`` from up to ``limit`` extractor caches.

    The generator counterpart to :meth:`VLMWanConnector.partial_feature_sum` /
    :meth:`VLMWanConnector.fit_feature_mean`: caches (``.pt`` files under
    ``cache_root``, the extractor's mirrored-layout output) are loaded **one at
    a time** on CPU, so peak RAM stays one cache. File order is ``sorted`` so
    the resulting calibration set — and thus the refitted ``feature_mean`` — is
    deterministic across runs.

    Args:
        cache_root: extraction output root (e.g. ``/outputs/vbvr/vlm_cache``).
        limit: maximum number of caches to yield (must be > 0).
    """
    count = 0
    for path in sorted(cache_root.rglob("*.pt")):
        if count >= limit:
            return
        rec = torch.load(path, map_location="cpu", weights_only=False)
        yield rec["hidden"]
        count += 1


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
        latents = (
            latents
            + self.cross_attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)[0]
        )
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
        reasoning_only: when ``True``, the resampler cross-attention (and the
            anchor-loss pooled target) attend ONLY reasoning-region tokens
            (:data:`~think_gen.conditioning.REASONING_REGIONS` = THINK), dropping
            image/instruction context. Persisted as a registered buffer so the
            eval loader reconstructs the exact masking from the checkpoint alone.
            Defaults to ``False`` → byte-for-byte identical to the all-token path.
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
        reasoning_only: bool = False,
    ) -> None:
        super().__init__()
        if d_dit % num_heads != 0:
            raise ValueError(f"d_dit={d_dit} must be divisible by num_heads={num_heads}")
        self.d_vlm = d_vlm
        self.n_tap_layers = n_tap_layers
        self.d_dit = d_dit
        self.num_latents = num_latents

        # Reasoning-only masking flag, stored as a 0-dim long BUFFER (not a plain
        # attribute) so it round-trips through the checkpoint: the conditioned-eval
        # loader rebuilds the connector and restores this via load_state_dict,
        # reproducing the exact train-time masking with no extra wiring. 0 (default)
        # keeps every token → identical to the pre-flag behavior; 1 keeps only the
        # reasoning-region tokens (see forward / pooled_input_target).
        self.register_buffer("reasoning_only", torch.tensor(int(reasoning_only), dtype=torch.long))

        # Per-layer per-dim CALIBRATION MEAN of the raw VLM features, subtracted
        # BEFORE the projection. This is the load-bearing preprocessing (probe-
        # verified 2026-07-09, docs/vlm-conditioning-rca.md §1.5): Qwen massive
        # activations put a near-constant vector on every token (top dim 200-550x
        # the median), which dominates every dot product and makes the projected
        # context look collapsed (between-clip cos 0.96) even though the task signal
        # is intact. Centering removes it (cos -> ~0) and restores attention
        # contrast; RMSNorm alone (below) cannot — it is per-token scale only.
        # A registered BUFFER: fitted once over a calibration sample via
        # fit_feature_mean(), saved in the checkpoint, so train/eval stay consistent.
        # Zeros until fitted → a no-op (backward compatible).
        self.register_buffer("feature_mean", torch.zeros(n_tap_layers, d_vlm))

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

    @torch.no_grad()
    def partial_feature_sum(
        self, hidden_samples: Iterable[torch.Tensor]
    ) -> tuple[torch.Tensor, int, int]:
        """Stream a (shard of a) calibration set into a running token-sum.

        Streams: only the running ``[L, d_vlm]`` fp64 sum and a single sample are
        held at once, so peak RAM is one cache regardless of how many are folded
        in. Pass a **generator** that loads one cache per step (not a materialized
        list) to keep the whole set off the heap — 1000 bf16 caches would
        otherwise pin ~114 GiB, past a 160 GiB pod cap.

        This is the building block for a **distributed** fit: each rank folds in
        its own disjoint shard, the ``(total, n_tokens)`` are summed across ranks
        with one all-reduce, then :meth:`set_feature_mean_from_sum` finalises the
        mean on every rank. Because all ranks share the one all-reduce, none
        stalls the others past the NCCL collective watchdog.

        Args:
            hidden_samples: iterable of ``[L, T, d_vlm]`` cached hidden tensors
                (any T).

        Returns:
            ``(total, n_tokens, n_caches)`` — ``total`` is the ``[L, d_vlm]`` fp64
            per-layer per-dim sum over all tokens; the mean is ``total / n_tokens``.
        """
        total = torch.zeros(self.n_tap_layers, self.d_vlm, dtype=torch.float64)
        n_tokens = 0
        n_caches = 0
        for h in hidden_samples:
            total += h.to(torch.float64).sum(dim=1)  # [L,d]
            n_tokens += h.shape[1]
            n_caches += 1
            del h  # free this cache before the generator loads the next (peak = 1)
        return total, n_tokens, n_caches

    def set_feature_mean_from_sum(self, total: torch.Tensor, n_tokens: int) -> None:
        """Finalise :attr:`feature_mean` from a (possibly reduced) token-sum.

        No-op when ``n_tokens <= 0`` (feature_mean left at zeros → centering
        no-op), so an empty calibration set — or a rank whose shard was empty
        before the all-reduce — stays safe.
        """
        if n_tokens <= 0:
            return
        self.feature_mean.copy_((total / n_tokens).to(self.feature_mean.dtype))

    def fit_feature_mean(self, hidden_samples: Iterable[torch.Tensor]) -> tuple[int, int]:
        """Single-process fit: stream the whole calibration set and finalise.

        Convenience wrapper over :meth:`partial_feature_sum` +
        :meth:`set_feature_mean_from_sum` for the overfit harness and tests. For
        the multi-rank trainer, shard across ranks and all-reduce instead.

        Returns:
            ``(n_caches, n_tokens)`` consumed. ``feature_mean`` is left unchanged
            (zeros → centering no-op) when the iterable is empty.
        """
        total, n_tokens, n_caches = self.partial_feature_sum(hidden_samples)
        self.set_feature_mean_from_sum(total, n_tokens)
        return n_caches, n_tokens

    def pooled_input_target(
        self, hidden: torch.Tensor, token_region: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Pooled centered VLM feature per clip → the anchor-loss target.

        Centers the raw features with the fitted :attr:`feature_mean` (same as
        :meth:`forward`), then pools over layers ``L`` and tokens ``T``:
        ``[B, L, T, d_vlm] → [B, d_vlm]``. This pooled feature is verifiably
        discriminative (kNN 90-100%), so aligning the connector output toward it
        makes a clip-invariant constant output strictly suboptimal (S2 Fix A). The
        target is meant to be used detached (a frozen regression target).

        When :attr:`reasoning_only` is set AND ``token_region`` is supplied, the
        pool is restricted to reasoning-region tokens only (masked mean over the
        VALID ``(L, T)`` positions), so the align target matches the reasoning-only
        cross-attention input. Otherwise (flag 0, or no ``token_region``) the exact
        all-token mean is preserved — byte-identical to the pre-flag numerics.
        """
        feature_mean = self.get_buffer("feature_mean")
        hidden = hidden - feature_mean.to(hidden.dtype)[None, :, None, :]
        if bool(self.reasoning_only) and token_region is not None:
            # True = keep; mask over tokens, then mean over VALID (L, T) positions
            # only (do not average in the masked-out tokens).
            keep = reasoning_token_mask(token_region).to(hidden.dtype)  # [B, T]
            w = keep[:, None, :, None]  # [B, 1, T, 1] → broadcasts over L and d
            num = (hidden * w).sum(dim=(1, 2))  # [B, d_vlm]
            # valid position count = n_valid tokens × L layers
            count = (keep.sum(dim=1) * hidden.shape[1]).clamp_min(1.0)  # [B]
            pooled: torch.Tensor = num / count[:, None]
        else:
            pooled = hidden.mean(dim=(1, 2))
        return pooled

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
                When :attr:`reasoning_only` is set and this is ``None``, it is
                synthesized as the reasoning keep-mask; an explicitly passed
                ``token_mask`` always wins (caller override).

        Returns:
            ``[B, num_latents, d_dit]`` conditioning tokens.
        """
        b, layers, t, _ = hidden.shape
        if layers != self.n_tap_layers:
            raise ValueError(f"expected L={self.n_tap_layers} tapped layers, got {layers}")

        # Reasoning-only: attend ONLY reasoning-region tokens by feeding the
        # resampler cross-attention a keep-mask. Only when no explicit token_mask
        # was passed (the caller override wins) and the flag is set → flag 0 keeps
        # token_mask None and the path below is byte-identical to before.
        if token_mask is None and bool(self.reasoning_only):
            token_mask = reasoning_token_mask(token_region)

        # Center raw features per-layer per-dim (kills the massive-activation
        # constant) BEFORE projecting. No-op until feature_mean is fitted.
        hidden = hidden - self.feature_mean.to(hidden.dtype)[None, :, None, :]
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
