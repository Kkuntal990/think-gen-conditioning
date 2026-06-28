"""Unit tests for the two-stage cache selection (extract_vlm_features.select_two_stage).

Validates that ONE causal forward yields a prefill view (img+instr+first-K think)
and a post-gen view (img+instr+last-M think) sharing the image columns, tagged by a
stage bitmask — without duplicating the storage-dominant image region.
"""
from __future__ import annotations

import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "data"))

from think_gen.conditioning import TokenRegion as R  # noqa: E402
from extract_vlm_features import select_two_stage  # noqa: E402


def _build(n_img: int, n_instr: int, n_think: int, n_other: int = 2):
    regs = ([int(R.OTHER)] * n_other + [int(R.IMAGE)] * n_img
            + [int(R.INSTRUCTION)] * n_instr + [int(R.THINK)] * n_think)
    regions = torch.tensor(regs, dtype=torch.int8)
    seq, lyr, d = len(regs), 8, 4
    hidden = torch.arange(lyr * seq * d, dtype=torch.float32).reshape(lyr, seq, d)
    return hidden, regions


def _views(stage):
    s = stage.int()
    return int(((s & 1) > 0).sum()), int(((s & 2) > 0).sum())


def test_disjoint_long_think_keeps_union_and_drops_gap_and_other():
    h, r = _build(1024, 137, 2000)
    hk, rk, sm = select_two_stage(h, r, prefill_tokens=16, postgen_tokens=768)
    ctx = 1024 + 137
    assert hk.shape == (8, ctx + 784, 4)           # ctx + (16 + 768) union, no gap kept
    pre, post = _views(sm)
    assert pre == ctx + 16 and post == ctx + 768   # the two views
    assert int((rk == int(R.THINK)).sum()) == 784  # disjoint slices
    assert int((rk == int(R.OTHER)).sum()) == 0    # scaffolding dropped
    assert int((rk == int(R.IMAGE)).sum()) == 1024  # image stored ONCE


def test_short_think_overlaps_so_first_tokens_are_in_both_views():
    h, r = _build(1024, 137, 100)
    hk, rk, sm = select_two_stage(h, r, prefill_tokens=16, postgen_tokens=768)
    ctx = 1024 + 137
    assert hk.shape[1] == ctx + 100                # last-768 covers all 100 think tokens
    pre, post = _views(sm)
    assert pre == ctx + 16 and post == ctx + 100
    # context (3) + the 16 prefill think tokens are also in the postgen view -> stage 3
    assert int(((sm.int() & 3) == 3).sum()) == ctx + 16


def test_think_shorter_than_prefill_keeps_everything():
    h, r = _build(10, 5, 8)
    hk, rk, sm = select_two_stage(h, r, prefill_tokens=16, postgen_tokens=768)
    pre, post = _views(sm)
    assert hk.shape[1] == 15 + 8 and pre == 15 + 8 and post == 15 + 8


def test_two_stage_output_feeds_connector_end_to_end():
    # The whole v2 read path: select_two_stage's (hidden, regions, stage_mask) must
    # drop straight into the connector (with the batch dim added) and produce N tokens.
    from think_gen.connector import VLMWanConnector

    h, r = _build(64, 12, 2000)  # _build uses L=8 tapped layers, d=4
    hk, rk, sm = select_two_stage(h, r, prefill_tokens=16, postgen_tokens=768)
    conn = VLMWanConnector(d_vlm=4, n_tap_layers=8, d_dit=12, num_latents=5, num_heads=2).eval()
    with torch.no_grad():
        out = conn(hk.unsqueeze(0), rk.unsqueeze(0), stage_mask=sm.unsqueeze(0))
    assert out.shape == (1, 5, 12)
    assert torch.isfinite(out).all()


# --------------------------------------------------------------------------- #
# select_stage_view — the prefill-only ablation (drops the post-gen window)
# --------------------------------------------------------------------------- #
def test_select_stage_view_prefill_drops_postgen_window():
    from think_gen.connector import select_stage_view

    h, r = _build(64, 12, 2000)
    hk, rk, sm = select_two_stage(h, r, prefill_tokens=16, postgen_tokens=768)
    ctx = 64 + 12
    hb, _, _ = select_stage_view(hk, rk, sm, view="both")  # both = unchanged
    assert hb.shape == hk.shape
    hp, rp, sp = select_stage_view(hk, rk, sm, view="prefill")
    assert hp.shape == (8, ctx + 16, 4)                  # ctx + first-16 think only
    assert bool(((sp.int() & 1) > 0).all())              # every kept col is in the prefill view
    assert int((rp == int(R.THINK)).sum()) == 16         # post-gen window dropped
    assert int((rp == int(R.IMAGE)).sum()) == 64         # context retained


def test_select_stage_view_v1_passthrough_and_invalid():
    from think_gen.connector import select_stage_view

    h, r = _build(8, 4, 10)
    hk, rk, _ = select_two_stage(h, r, prefill_tokens=16, postgen_tokens=768)
    h2, _, sm2 = select_stage_view(hk, rk, None, view="prefill")  # v1 (no mask) → unchanged
    assert sm2 is None and h2.shape == hk.shape
    with pytest.raises(ValueError):
        select_stage_view(hk, rk, rk, view="bogus")


def test_select_stage_view_prefill_feeds_connector():
    from think_gen.connector import VLMWanConnector, select_stage_view

    h, r = _build(64, 12, 2000)
    hk, rk, sm = select_two_stage(h, r, prefill_tokens=16, postgen_tokens=768)
    hp, rp, sp = select_stage_view(hk, rk, sm, view="prefill")
    conn = VLMWanConnector(d_vlm=4, n_tap_layers=8, d_dit=12, num_latents=5, num_heads=2).eval()
    with torch.no_grad():
        out = conn(hp.unsqueeze(0), rp.unsqueeze(0), stage_mask=sp.unsqueeze(0))
    assert out.shape == (1, 5, 12) and torch.isfinite(out).all()
