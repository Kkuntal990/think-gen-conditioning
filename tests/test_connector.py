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
    assert conn.d_vlm == 2560 and conn.d_dit == 3072 and conn.n_tap_layers == 8
    assert conn.proj_w.shape == (8, 2560, 3072)
