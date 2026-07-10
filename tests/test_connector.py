"""Tests for the VLM→WAN connector (CPU, tiny dims)."""

from __future__ import annotations

import pytest
import torch

from think_gen.conditioning import TokenRegion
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
