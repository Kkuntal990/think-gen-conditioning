"""Tests for the hard gate metrics (think_gen.instrumentation)."""

from __future__ import annotations

import json

import torch

# Reuse the wan_patch test stubs (same contracts) AND their dims — the stub
# connector is built at that module's DIM/HEADS.
from tests.test_wan_patch import (  # noqa: E402,F401
    DIM,
    HEADS,
    _connector,
    _CrossAttn,
    _PipeStub,
)
from think_gen.connector import VLMWanConnector
from think_gen.instrumentation import (
    METRICS_FILENAME,
    ConditioningMonitor,
    evaluate_gates,
    pairwise_cos_mean,
)
from think_gen.wan_patch import patch_wan_pipeline


def _feat(t: int = 7, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "hidden": torch.randn(3, t, 16, generator=g),
        "token_region": torch.ones(t, dtype=torch.int8),
    }


# --------------------------------------------------------------------------- #
# metric math
# --------------------------------------------------------------------------- #
def test_pairwise_cos_extremes() -> None:
    same = torch.ones(4, 8)
    assert abs(pairwise_cos_mean(same) - 1.0) < 1e-6
    ortho = torch.eye(4, 8)
    assert abs(pairwise_cos_mean(ortho)) < 1e-6


def test_monitor_connector_metrics(tmp_path) -> None:
    mon = ConditioningMonitor(str(tmp_path), every=1)
    # identical tokens across clips -> between-clip cos ~1; identical within -> ~1
    tok = torch.ones(1, 5, DIM)
    mon.record_connector(tok)
    mon.record_connector(tok.clone())
    assert mon._pending["within_clip_token_cos"] > 0.999
    assert mon._pending["connector_between_clip_cos"] > 0.999
    # distinct random clips -> between-clip cos well below 1
    mon2 = ConditioningMonitor(str(tmp_path / "b"), every=1)
    for seed in range(4):
        g = torch.Generator().manual_seed(seed)
        mon2.record_connector(torch.randn(1, 5, DIM, generator=g))
    assert mon2._pending["connector_between_clip_cos"] < 0.9


def test_monitor_flushes_jsonl(tmp_path) -> None:
    mon = ConditioningMonitor(str(tmp_path), every=2)
    mon.record_connector(torch.randn(1, 5, DIM))
    # contributions are post-projection: dose = vlm_out / text_out
    mon.record_branch(0, text_out_norm=10.0, vlm_out_norm=2.0, scale=0.05, raw_ratio=100.0)
    mon.tick()  # step 0: measuring -> flush
    mon.tick()  # step 1: not measuring
    lines = (tmp_path / METRICS_FILENAME).read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["step"] == 0
    assert rec["blocks"]["0"]["raw_ratio"] == 100.0  # pre-projection attn ratio (provenance)
    assert rec["dose_ratio_mean"] == 0.2  # 2.0 / 10.0 residual-contribution ratio
    assert rec["branch_scale_max"] == 0.05


def test_grad_group_norms(tmp_path) -> None:
    mon = ConditioningMonitor(str(tmp_path), every=1)
    conn = VLMWanConnector(
        d_vlm=16, n_tap_layers=3, d_dit=DIM, num_latents=5, depth=1, num_heads=HEADS, ffn_mult=2
    )
    branch_holder = _CrossAttn(DIM, HEADS)
    from think_gen.wan_patch import DecoupledVLMCrossAttn

    br = DecoupledVLMCrossAttn(branch_holder)
    # no backward yet -> all None
    mon.record_grad_groups(conn, [br])
    assert all(v is None for v in mon._pending["grad_norms"].values())
    # fake grads -> norms recorded, orig.* excluded
    for p in list(conn.parameters()) + list(br.parameters()):
        p.grad = torch.ones_like(p)
    mon.record_grad_groups(conn, [br])
    g = mon._pending["grad_norms"]
    assert g["proj_w"] and g["proj_w"] > 0
    assert g["k_vlm"] and g["v_vlm"] and g["out_vlm"] and g["scale"]
    assert "orig" not in g


# --------------------------------------------------------------------------- #
# end-to-end wiring through the patched pipeline
# --------------------------------------------------------------------------- #
def test_pipeline_wiring_and_utilization(tmp_path) -> None:
    torch.manual_seed(0)
    pipe = _PipeStub(DIM, num_blocks=3, num_heads=HEADS)
    mon = ConditioningMonitor(str(tmp_path), every=1, util_every=1)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0, 1], monitor=mon)
    # nudge the branch off its zero-init identity so plan vs null-plan differ
    for i in (0, 1):
        with torch.no_grad():
            torch.nn.init.normal_(pipe.dit.blocks[i].cross_attn.out_vlm.weight, std=0.1)
            pipe.dit.blocks[i].cross_attn.scale.fill_(0.5)

    x = torch.randn(1, 6, DIM)
    ctx = torch.randn(1, 4, DIM)
    out = pipe.model_fn(pipe.dit, x, ctx, vlm_feature=_feat())
    assert out.shape == x.shape
    assert mon.step_count == 1  # ticked once

    lines = (tmp_path / METRICS_FILENAME).read_text().strip().splitlines()
    rec = json.loads(lines[0])
    assert set(rec["blocks"].keys()) == {"0", "1"}
    assert rec["utilization"] > 0  # gate 0.5 -> plan vs null differ
    assert "connector_between_clip_cos" not in rec or rec["step"] == 0  # 1 clip: no pair yet

    # second clip -> between-clip cosine appears
    out2 = pipe.model_fn(pipe.dit, x, ctx, vlm_feature=_feat(seed=1))
    assert torch.is_tensor(out2)
    rec2 = json.loads((tmp_path / METRICS_FILENAME).read_text().strip().splitlines()[1])
    assert "connector_between_clip_cos" in rec2

    # features re-stashed after the null counterfactual (checkpoint-recompute safety)
    for i in (0, 1):
        assert pipe.dit.blocks[i].cross_attn.vlm_tokens is not None


def test_no_monitor_is_passive() -> None:
    torch.manual_seed(0)
    pipe = _PipeStub(DIM, num_blocks=2, num_heads=HEADS)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0])  # monitor=None
    x = torch.randn(1, 6, DIM)
    ctx = torch.randn(1, 4, DIM)
    out = pipe.model_fn(pipe.dit, x, ctx, vlm_feature=_feat())
    assert out.shape == x.shape


# --------------------------------------------------------------------------- #
# gate evaluation
# --------------------------------------------------------------------------- #
def test_evaluate_gates_dead_run_signature() -> None:
    """The 2026-06 failed run's numbers must FAIL the triage gates."""
    records = [
        {
            "step": 5000,
            "connector_between_clip_cos": 1.0,
            "within_clip_token_cos": 1.0,
            "dose_ratio_mean": 0.00005,
            "utilization": 0.0001,
            "text_rescue": 0.001,  # positive: plan does NOT rescue null-text loss
            "branch_scale_max": 0.0012,
            "grad_norms": {"proj_w": 0.0, "resampler": 0.0},
        }
    ]
    gates = evaluate_gates(records, profile="triage")
    assert gates["connector_between_clip_cos"]["passed"] is False
    assert gates["within_clip_token_cos"]["passed"] is False
    assert gates["dose_ratio_mean"]["passed"] is False
    assert gates["utilization"]["passed"] is False
    assert gates["text_rescue"]["passed"] is False
    assert gates["branch_scale_max"]["passed"] is False
    assert gates["grad_norms"]["passed"] is False


def test_evaluate_gates_healthy_run() -> None:
    records = [
        {
            "step": 5000,
            "connector_between_clip_cos": 0.62,
            "within_clip_token_cos": 0.7,
            "dose_ratio_mean": 0.05,
            "utilization": 0.02,
            "text_rescue": -0.008,  # negative: plan reduces null-text loss
            "branch_scale_max": 0.02,
            "grad_norms": {"proj_w": 0.5, "resampler": 2.0, "v_vlm": 0.9},
        }
    ]
    gates = evaluate_gates(records, profile="triage")
    assert all(g["passed"] for g in gates.values())


def test_kill_profile_passes_barely_live_branch() -> None:
    """E0: a branch that is live but not yet utilized passes 'kill', fails 'triage'."""
    records = [
        {
            "step": 400,
            "connector_between_clip_cos": 0.7,  # not collapsed
            "within_clip_token_cos": 0.9,
            "dose_ratio_mean": 0.03,  # in kill band, sane
            "branch_scale_max": 0.011,  # moved off init
            "grad_norms": {"proj_w": 0.4, "k_vlm": 0.1, "v_vlm": 0.8, "resampler": 1.2},
        }
    ]
    kill = evaluate_gates(records, profile="kill")
    assert all(g["passed"] for g in kill.values() if g["passed"] is not None)
    assert kill["grad_norms"]["passed"] is True  # the headline plumbing check


def test_kill_profile_rejects_broken_plumbing() -> None:
    records = [
        {
            "step": 400,
            "connector_between_clip_cos": 0.999,  # collapsed already
            "dose_ratio_mean": 0.9,  # exploded > 0.5x text
            "branch_scale_max": 0.0,
            "grad_norms": {"proj_w": 0.0, "resampler": 0.0},  # zero: deadlock
        }
    ]
    kill = evaluate_gates(records, profile="kill")
    assert kill["connector_between_clip_cos"]["passed"] is False
    assert kill["dose_ratio_mean"]["passed"] is False
    assert kill["grad_norms"]["passed"] is False


def test_evaluate_gates_early_steps_not_applicable() -> None:
    records = [{"step": 500, "utilization": 0.0, "text_rescue": 0.0, "branch_scale_max": 0.0}]
    gates = evaluate_gates(records, profile="triage")
    assert gates["utilization"]["passed"] is None  # too early to judge
    assert gates["text_rescue"]["passed"] is None
    assert gates["branch_scale_max"]["passed"] is None
