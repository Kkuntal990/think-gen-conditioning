"""Tests for the VLM→WAN connector (CPU, tiny dims)."""

from __future__ import annotations

import pytest
import torch

from think_gen.conditioning import TokenRegion, reasoning_token_mask
from think_gen.connector import VLMWanConnector

# Tiny config so the module is cheap to instantiate on CPU.
TINY = dict(d_vlm=16, n_tap_layers=3, d_dit=12, num_latents=5, depth=2, num_heads=2, ffn_mult=2)


def _make(b: int, t: int):
    hidden = torch.randn(b, TINY["n_tap_layers"], t, TINY["d_vlm"])
    region = torch.randint(0, len(TokenRegion), (b, t))
    return hidden, region


def test_output_shape() -> None:
    conn = VLMWanConnector(**TINY)
    hidden, region = _make(b=2, t=7)
    out = conn(hidden, region)
    assert out.shape == (2, TINY["num_latents"], TINY["d_dit"])


def test_feature_mean_buffer_defaults_to_noop() -> None:
    # Unfitted feature_mean is zeros -> centering is a no-op (backward compatible).
    conn = VLMWanConnector(**TINY)
    assert torch.count_nonzero(conn.feature_mean) == 0
    assert conn.feature_mean.shape == (TINY["n_tap_layers"], TINY["d_vlm"])


def test_fit_feature_mean_and_center() -> None:
    conn = VLMWanConnector(**TINY)
    # samples with a big per-dim offset (simulating massive-activation constant)
    offset = torch.zeros(TINY["n_tap_layers"], TINY["d_vlm"])
    offset[:, 0] = 500.0  # one dominant constant dim
    samples = [
        torch.randn(TINY["n_tap_layers"], 6, TINY["d_vlm"]) + offset[:, None, :] for _ in range(8)
    ]
    n_caches, n_tokens = conn.fit_feature_mean(samples)
    assert (n_caches, n_tokens) == (8, 48)  # 8 samples x 6 tokens
    # the fitted mean recovers the offset on the dominant dim
    assert conn.feature_mean[0, 0] > 400.0
    # a buffer -> present in state_dict (saved with the checkpoint, consistent train/eval)
    assert "feature_mean" in conn.state_dict()


def test_fit_feature_mean_streaming_matches_list() -> None:
    # A generator (streamed, one cache in RAM at a time) must give the SAME mean
    # as the equivalent materialized list — this is the memory-safe path used in
    # training to avoid pinning the whole calibration set (~114 GiB) at once.
    torch.manual_seed(0)
    samples = [torch.randn(TINY["n_tap_layers"], 4, TINY["d_vlm"]) for _ in range(6)]

    conn_list = VLMWanConnector(**TINY)
    conn_list.fit_feature_mean(list(samples))

    conn_gen = VLMWanConnector(**TINY)
    consumed = []

    def _stream():  # yields one at a time; assert peak references stay at 1
        for s in samples:
            consumed.append(1)
            yield s

    n_caches, n_tokens = conn_gen.fit_feature_mean(_stream())
    assert (n_caches, n_tokens) == (6, 24)
    assert len(consumed) == 6  # generator fully drained
    torch.testing.assert_close(conn_gen.feature_mean, conn_list.feature_mean)


def test_fit_feature_mean_empty_is_noop() -> None:
    # Empty iterable -> feature_mean left at zeros (centering no-op), returns (0, 0).
    conn = VLMWanConnector(**TINY)
    assert conn.fit_feature_mean(iter(())) == (0, 0)
    assert torch.count_nonzero(conn.feature_mean) == 0


def test_sharded_fit_matches_single_process() -> None:
    # The distributed path (partial_feature_sum per rank -> sum the reductions ->
    # set_feature_mean_from_sum) must recover the SAME mean as a single-process fit
    # over the union. This is the correctness guarantee behind sharding the calib
    # read across ranks; here we emulate the all-reduce with a plain tensor sum.
    torch.manual_seed(0)
    samples = [torch.randn(TINY["n_tap_layers"], t, TINY["d_vlm"]) for t in (3, 5, 4, 6, 2)]

    ref = VLMWanConnector(**TINY)
    ref.fit_feature_mean(samples)

    world = 3  # uneven shards (sizes 2,2,1) incl. differing token counts per rank
    sharded = VLMWanConnector(**TINY)
    grand_total = torch.zeros(TINY["n_tap_layers"], TINY["d_vlm"], dtype=torch.float64)
    grand_tokens = 0
    for rank in range(world):
        part, n_tok, n_cache = sharded.partial_feature_sum(samples[rank::world])
        grand_total += part  # stands in for dist.all_reduce(SUM)
        grand_tokens += n_tok
    sharded.set_feature_mean_from_sum(grand_total, grand_tokens)

    assert grand_tokens == sum(s.shape[1] for s in samples)
    torch.testing.assert_close(sharded.feature_mean, ref.feature_mean)


def test_set_feature_mean_from_sum_empty_shard_is_noop() -> None:
    # A rank whose shard is empty contributes zeros/0 tokens; finalising with 0
    # tokens must not divide-by-zero and must leave feature_mean untouched.
    conn = VLMWanConnector(**TINY)
    total, n_tok, n_cache = conn.partial_feature_sum(iter(()))
    assert (n_tok, n_cache) == (0, 0)
    assert total.shape == (TINY["n_tap_layers"], TINY["d_vlm"])
    conn.set_feature_mean_from_sum(total, n_tok)
    assert torch.count_nonzero(conn.feature_mean) == 0


def test_token_count_independent_of_input_length() -> None:
    # Variable T (image+think length differs per clip) must still yield N tokens.
    conn = VLMWanConnector(**TINY)
    assert conn(*_make(1, 4))[0].shape == conn(*_make(1, 200))[0].shape


def test_padding_mask_changes_output_but_not_shape() -> None:
    conn = VLMWanConnector(**TINY).eval()
    hidden, region = _make(b=1, t=10)
    full = torch.ones(1, 10, dtype=torch.bool)
    half = full.clone()
    half[:, 5:] = False
    with torch.no_grad():
        o_full = conn(hidden, region, token_mask=full)
        o_half = conn(hidden, region, token_mask=half)
    assert o_full.shape == o_half.shape == (1, TINY["num_latents"], TINY["d_dit"])
    assert not torch.allclose(o_full, o_half)  # masking real tokens must matter


def test_gradients_flow_to_key_params() -> None:
    conn = VLMWanConnector(**TINY)
    hidden, region = _make(b=2, t=6)
    conn(hidden, region).pow(2).mean().backward()
    for name in ("proj_w", "latents", "layer_emb"):
        g = dict(conn.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all(), name
    assert conn.region_emb.weight.grad is not None


def test_wrong_layer_count_raises() -> None:
    conn = VLMWanConnector(**TINY)
    bad = torch.randn(1, TINY["n_tap_layers"] + 1, 5, TINY["d_vlm"])
    with pytest.raises(ValueError):
        conn(bad, torch.zeros(1, 5, dtype=torch.long))


def test_heads_must_divide_dim() -> None:
    with pytest.raises(ValueError):
        VLMWanConnector(d_dit=10, num_heads=3)


def test_large_vlm_activations_do_not_nan() -> None:
    # The Sana RMSNorm rescue should tame huge decoder-LLM activations.
    conn = VLMWanConnector(**TINY).eval()
    hidden, region = _make(b=1, t=8)
    with torch.no_grad():
        out = conn(hidden * 1000.0, region)
    assert torch.isfinite(out).all()


def test_default_dims_match_qwen3vl_to_wan() -> None:
    conn = VLMWanConnector()
    assert conn.d_vlm == 4096 and conn.d_dit == 3072 and conn.n_tap_layers == 8
    assert conn.proj_w.shape == (8, 4096, 3072)  # Qwen3-VL-8B (d_vlm 4096) → TI2V-5B


# --------------------------------------------------------------------------- #
# v2 two-stage cache: stage_mask cue
# --------------------------------------------------------------------------- #
def _stage(b: int, t: int):
    # valid stored bitmask values: 1 (prefill-only), 2 (post-gen-only), 3 (shared ctx)
    return torch.randint(1, 4, (b, t))


def test_stage_mask_accepted_and_shape_unchanged() -> None:
    conn = VLMWanConnector(**TINY)
    hidden, region = _make(b=2, t=7)
    out = conn(hidden, region, stage_mask=_stage(2, 7))
    assert out.shape == (2, TINY["num_latents"], TINY["d_dit"])


def test_stage_mask_changes_output_and_distinguishes_views() -> None:
    conn = VLMWanConnector(**TINY).eval()
    hidden, region = _make(b=1, t=9)
    sm_ctx = torch.full((1, 9), 3)  # all shared-context
    sm_pre = torch.full((1, 9), 1)  # all prefill-only
    with torch.no_grad():
        o_none = conn(hidden, region)
        o_ctx = conn(hidden, region, stage_mask=sm_ctx)
        o_pre = conn(hidden, region, stage_mask=sm_pre)
    assert not torch.allclose(o_none, o_ctx)  # adding the stage cue matters
    assert not torch.allclose(o_ctx, o_pre)  # prefill vs context are distinguished


def test_v1_backward_compat_no_stage_mask() -> None:
    # Without stage_mask the connector must behave exactly as a v1 reader.
    conn = VLMWanConnector(**TINY).eval()
    hidden, region = _make(b=1, t=8)
    with torch.no_grad():
        assert torch.allclose(conn(hidden, region), conn(hidden, region, stage_mask=None))


def test_gradients_flow_to_stage_emb() -> None:
    conn = VLMWanConnector(**TINY)
    hidden, region = _make(b=2, t=6)
    conn(hidden, region, stage_mask=_stage(2, 6)).pow(2).mean().backward()
    g = conn.stage_emb.weight.grad
    assert g is not None and torch.isfinite(g).all()


def test_iter_cache_hidden_streams_sorted_and_limited(tmp_path) -> None:
    # The eval's --refit-feature-mean fallback: deterministic (sorted) order, hard
    # limit, mirrored-layout .pt caches, one record loaded at a time.
    from think_gen.connector import iter_cache_hidden

    shapes = {}
    for name in ("b/clip2.pt", "a/clip1.pt", "c/clip3.pt"):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        hidden = torch.randn(TINY["n_tap_layers"], 4, TINY["d_vlm"])
        torch.save({"hidden": hidden, "token_region": torch.zeros(4)}, p)
        shapes[name] = hidden
    got = list(iter_cache_hidden(tmp_path, limit=2))
    assert len(got) == 2  # limit respected
    assert torch.equal(got[0], shapes["a/clip1.pt"])  # sorted rglob order
    assert torch.equal(got[1], shapes["b/clip2.pt"])

    # And it plugs straight into the streaming fit (the refit path end-to-end).
    conn = VLMWanConnector(**TINY)
    n_caches, n_tokens = conn.fit_feature_mean(iter_cache_hidden(tmp_path, limit=3))
    assert (n_caches, n_tokens) == (3, 12)
    manual = torch.cat([shapes[k] for k in sorted(shapes)], dim=1).mean(dim=1)
    assert torch.allclose(conn.feature_mean, manual, atol=1e-5)


# --------------------------------------------------------------------------- #
# reasoning-only masking (attend only THINK tokens)
# --------------------------------------------------------------------------- #
def _mixed_region(b: int, t: int) -> torch.Tensor:
    # Deterministic mix that always contains BOTH reasoning (THINK=3) and
    # non-reasoning (IMAGE=1, INSTRUCTION=2, OTHER=0) tokens, so masking is a no-op
    # nowhere and changes the output somewhere.
    base = torch.tensor([1, 2, 3, 0])  # image, instruction, think, other
    row = base.repeat((t + 3) // 4)[:t]
    return row.unsqueeze(0).expand(b, t).contiguous()


def _reference_forward(
    conn: VLMWanConnector,
    hidden: torch.Tensor,
    region: torch.Tensor,
    stage_mask: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    # Mirrors the PRE-flag forward exactly (no reasoning_only branch) so a flag-off
    # run can be asserted bit-identical to the old implementation.
    b, layers, t, _ = hidden.shape
    h = hidden - conn.feature_mean.to(hidden.dtype)[None, :, None, :]
    x = torch.einsum("bltv,lvd->bltd", h, conn.proj_w) + conn.proj_b[None, :, None, :]
    x = x + conn.layer_emb[None, :, None, :]
    x = x + conn.region_emb(region.long())[:, None, :, :]
    if stage_mask is not None:
        x = x + conn.stage_emb(stage_mask.long())[:, None, :, :]
    x = conn.in_norm(x)
    context = x.reshape(b, layers * t, conn.d_dit)
    kpm = None
    if token_mask is not None:
        invalid = ~token_mask.bool()
        kpm = invalid[:, None, :].expand(b, layers, t).reshape(b, layers * t)
    latents = conn.latents.unsqueeze(0).expand(b, -1, -1).contiguous()
    for block in conn.blocks:
        latents = block(latents, context, kpm)
    return conn.out_norm(latents)


def test_reasoning_only_defaults_off_and_round_trips_state_dict() -> None:
    # New flag defaults to current behavior; the buffer is a saved 0-dim long.
    conn = VLMWanConnector(**TINY)
    assert int(conn.reasoning_only) == 0
    assert "reasoning_only" in conn.state_dict()

    on = VLMWanConnector(**TINY, reasoning_only=True)
    assert int(on.reasoning_only) == 1
    # The eval loader rebuilds the structure and restores masking from the ckpt.
    reloaded = VLMWanConnector(**TINY)  # default off
    reloaded.load_state_dict(on.state_dict())
    assert int(reloaded.reasoning_only) == 1


def test_reasoning_only_off_is_byte_identical_to_pre_flag_forward() -> None:
    # Regression guard: with the flag off, forward must be BIT-IDENTICAL to the
    # pre-flag implementation (reference recomputation) for the same inputs/weights.
    conn = VLMWanConnector(**TINY).eval()
    hidden, _ = _make(b=1, t=9)
    region = _mixed_region(1, 9)
    stage = _stage(1, 9)
    with torch.no_grad():
        assert torch.equal(conn(hidden, region), _reference_forward(conn, hidden, region))
        assert torch.equal(
            conn(hidden, region, stage_mask=stage),
            _reference_forward(conn, hidden, region, stage_mask=stage),
        )


def test_reasoning_only_forward_attends_only_reasoning_tokens() -> None:
    # Flag-on (auto mask) must equal a hand-masked flag-off run, and must DIFFER
    # from the all-token run — i.e. it truly attends only reasoning tokens.
    on = VLMWanConnector(**TINY, reasoning_only=True).eval()
    off = VLMWanConnector(**TINY).eval()
    sd = on.state_dict()
    del sd["reasoning_only"]  # keep off's flag at 0; copy only the trained weights
    off.load_state_dict(sd, strict=False)

    hidden, _ = _make(b=1, t=12)
    region = _mixed_region(1, 12)
    hand_mask = reasoning_token_mask(region)
    with torch.no_grad():
        o_on = on(hidden, region)  # flag on → mask synthesized
        o_hand = off(hidden, region, token_mask=hand_mask)  # explicit same mask
        o_all = off(hidden, region)  # all tokens
    torch.testing.assert_close(o_on, o_hand)  # auto mask == hand mask
    assert not torch.allclose(o_on, o_all)  # masking reasoning-only changed output


def test_reasoning_only_explicit_token_mask_overrides_flag() -> None:
    # An explicitly passed token_mask always wins over the auto reasoning mask.
    on = VLMWanConnector(**TINY, reasoning_only=True).eval()
    off = VLMWanConnector(**TINY).eval()
    sd = on.state_dict()
    del sd["reasoning_only"]
    off.load_state_dict(sd, strict=False)

    hidden, _ = _make(b=1, t=10)
    region = _mixed_region(1, 10)
    caller_mask = torch.ones(1, 10, dtype=torch.bool)
    caller_mask[:, 3:] = False  # arbitrary, unrelated to region codes
    with torch.no_grad():
        o_on = on(hidden, region, token_mask=caller_mask)  # flag set but mask given
        o_off = off(hidden, region, token_mask=caller_mask)
    torch.testing.assert_close(o_on, o_off)  # flag ignored → identical


def test_pooled_input_target_unmasked_matches_all_token_mean() -> None:
    # Flag off (or no token_region): exact current numerics — centered all-token mean.
    conn = VLMWanConnector(**TINY)
    hidden = torch.randn(2, TINY["n_tap_layers"], 6, TINY["d_vlm"])
    region = _mixed_region(2, 6)
    centered = hidden - conn.feature_mean[None, :, None, :]
    expected = centered.mean(dim=(1, 2))
    torch.testing.assert_close(conn.pooled_input_target(hidden, region), expected)
    # backward-compat: token_region omitted entirely gives the identical result
    torch.testing.assert_close(conn.pooled_input_target(hidden), expected)


def test_pooled_input_target_reasoning_only_masks_before_pool() -> None:
    # Flag on: pool only over reasoning tokens (masked mean over valid (L, T)).
    conn = VLMWanConnector(**TINY, reasoning_only=True)
    # a nonzero feature_mean so centering is also exercised
    conn.feature_mean.copy_(torch.randn_like(conn.feature_mean))
    hidden = torch.randn(1, TINY["n_tap_layers"], 8, TINY["d_vlm"])
    region = torch.tensor([[3, 3, 1, 2, 3, 1, 2, 3]])  # 4 THINK tokens
    centered = hidden - conn.feature_mean[None, :, None, :]
    keep = region[0] == int(TokenRegion.THINK)
    expected = centered[:, :, keep, :].mean(dim=(1, 2))  # hand-masked mean over valid (L,T)
    got = conn.pooled_input_target(hidden, region)
    torch.testing.assert_close(got, expected)
    assert not torch.allclose(got, centered.mean(dim=(1, 2)))  # differs from all-token mean
