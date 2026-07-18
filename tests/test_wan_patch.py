"""Tests for the WAN monkey-patch (CPU, stubs mirroring DiffSynth's interface)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from think_gen.connector import VLMWanConnector
from think_gen.wan_patch import (
    DecoupledVLMCrossAttn,
    VLMConditioner,
    attach_vlm_branches,
    default_inject_layers,
    patch_wan_pipeline,
    set_vlm_conditioning_trainable,
)

DIM, HEADS = 12, 2


class _Attn(nn.Module):
    """Multi-head attention matching WAN's AttentionModule(q,k,v) contract."""

    def __init__(self, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        n = self.num_heads
        b, s, d = q.shape
        hd = d // n
        qh = q.view(b, s, n, hd).transpose(1, 2)
        kh = k.view(b, -1, n, hd).transpose(1, 2)
        vh = v.view(b, -1, n, hd).transpose(1, 2)
        x = F.scaled_dot_product_attention(qh, kh, vh)
        return x.transpose(1, 2).reshape(b, s, d)


class _CrossAttn(nn.Module):
    """Stub of WAN CrossAttention (has_image_input=False path)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.has_image_input = False
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = nn.RMSNorm(dim)
        self.norm_k = nn.RMSNorm(dim)
        self.attn = _Attn(num_heads)

    def forward(self, x, y):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(y))
        v = self.v(y)
        return self.o(self.attn(q, k, v))


class _Block(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm3 = nn.LayerNorm(dim)
        self.cross_attn = _CrossAttn(dim, num_heads)

    def forward(self, x, context):
        return x + self.cross_attn(self.norm3(x), context)


class _WanStub(nn.Module):
    def __init__(self, dim: int, num_blocks: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.blocks = nn.ModuleList(_Block(dim, num_heads) for _ in range(num_blocks))

    def forward(self, x, context):
        for block in self.blocks:
            x = block(x, context)
        return x


def _base_model_fn(dit, x, context, **kwargs):
    """Stand-in for model_fn_wan_video: reimplements the forward over dit.blocks."""
    return dit(x, context)


class _PipeStub(nn.Module):
    def __init__(self, dim: int, num_blocks: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.dit = _WanStub(dim, num_blocks, num_heads)
        self.model_fn = _base_model_fn


def _connector():
    return VLMWanConnector(
        d_vlm=16, n_tap_layers=3, d_dit=DIM, num_latents=5, depth=1, num_heads=HEADS, ffn_mult=2
    )


# --------------------------------------------------------------------------- #
# the load-bearing property: patched == baseline at init (out_vlm zero-init)
# --------------------------------------------------------------------------- #
def test_zero_init_identity() -> None:
    orig = _CrossAttn(DIM, HEADS).eval()
    wrap = DecoupledVLMCrossAttn(orig).eval()
    x, y = torch.randn(2, 7, DIM), torch.randn(2, 5, DIM)
    wrap.vlm_tokens = torch.randn(2, 4, DIM)  # present, but out_vlm is zero-init
    with torch.no_grad():
        assert torch.allclose(wrap(x, y), orig(x, y), atol=1e-6)


def test_kv_warm_started_from_text() -> None:
    orig = _CrossAttn(DIM, HEADS)
    wrap = DecoupledVLMCrossAttn(orig)
    # k_vlm / v_vlm start as copies of the text k / v (IP-Adapter)
    assert torch.allclose(wrap.k_vlm.weight, orig.k.weight)
    assert torch.allclose(wrap.v_vlm.weight, orig.v.weight)
    # out_vlm is zero (identity at init); scale is the 0.01 per-channel dose
    assert torch.count_nonzero(wrap.out_vlm.weight) == 0
    assert torch.allclose(wrap.scale, torch.full((DIM,), 0.01))


def test_open_scale_changes_output() -> None:
    orig = _CrossAttn(DIM, HEADS).eval()
    wrap = DecoupledVLMCrossAttn(orig).eval()
    # branch is inert until out_vlm moves off zero; nudge it, then a nonzero scale bites
    torch.nn.init.normal_(wrap.out_vlm.weight, std=0.1)
    wrap.scale.data.fill_(0.5)
    x, y = torch.randn(1, 6, DIM), torch.randn(1, 5, DIM)
    wrap.vlm_tokens = torch.randn(1, 4, DIM)
    with torch.no_grad():
        assert not torch.allclose(wrap(x, y), orig(x, y), atol=1e-5)


def test_none_tokens_falls_back_to_original() -> None:
    orig = _CrossAttn(DIM, HEADS).eval()
    wrap = DecoupledVLMCrossAttn(orig).eval()  # vlm_tokens is None
    x, y = torch.randn(1, 6, DIM), torch.randn(1, 5, DIM)
    with torch.no_grad():
        assert torch.allclose(wrap(x, y), orig(x, y), atol=1e-6)


def test_broadcast_to_batched_query_default_on_strict_off() -> None:
    # Default (legacy/training) behaviour: [1,N,d] tokens broadcast to a batched
    # query. With allow_broadcast=False (nested plan-CFG eval) the same forward
    # must fail LOUDLY — that broadcast is exactly how the plan leaks into a
    # batched cond+uncond pass.
    from think_gen.plan_cfg import PlanCFGDriftError

    wrap = DecoupledVLMCrossAttn(_CrossAttn(DIM, HEADS)).eval()
    wrap.vlm_tokens = torch.randn(1, 4, DIM)
    x, y = torch.randn(2, 6, DIM), torch.randn(2, 5, DIM)
    with torch.no_grad():
        assert wrap(x, y).shape == (2, 6, DIM)  # default: silent broadcast (legacy)
        wrap.allow_broadcast = False
        with pytest.raises(PlanCFGDriftError):
            wrap(x, y)
        # batch-1 plan-on passes (the nested router's third forward) still run
        assert wrap(x[:1], y[:1]).shape == (1, 6, DIM)


# --------------------------------------------------------------------------- #
# wiring: branches, conditioner, pipeline
# --------------------------------------------------------------------------- #
def test_default_inject_layers_first_third() -> None:
    assert default_inject_layers(30) == list(range(10))
    assert default_inject_layers(1) == [0]


def test_attach_branches_only_injected_and_idempotent() -> None:
    dit = _WanStub(DIM, num_blocks=4, num_heads=HEADS)
    attach_vlm_branches(dit, [0, 1])
    attach_vlm_branches(dit, [0, 1])  # idempotent: must not double-wrap
    assert isinstance(dit.blocks[0].cross_attn, DecoupledVLMCrossAttn)
    assert isinstance(dit.blocks[0].cross_attn.orig, _CrossAttn)
    assert isinstance(dit.blocks[2].cross_attn, _CrossAttn)


def test_conditioner_adds_batch_dim_and_clears() -> None:
    dit = _WanStub(DIM, num_blocks=2, num_heads=HEADS)
    branches = attach_vlm_branches(dit, [0])
    cond = VLMConditioner(_connector(), branches)
    cond.set_features(torch.randn(3, 8, 16), torch.randint(0, 4, (8,)))  # un-batched [L,T,d], [T]
    assert branches[0].vlm_tokens.shape == (1, 5, DIM)
    cond.set_features(None, None)
    assert branches[0].vlm_tokens is None


def test_patch_pipeline_runs_connector_via_model_fn() -> None:
    pipe = _PipeStub(DIM, num_blocks=3, num_heads=HEADS)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0, 1])
    assert pipe.vlm_inject_layers == [0, 1]
    feat = {"hidden": torch.randn(3, 8, 16), "token_region": torch.randint(0, 4, (8,))}
    out = pipe.model_fn(
        dit=pipe.dit, x=torch.randn(1, 6, DIM), context=torch.randn(1, 5, DIM), vlm_feature=feat
    )
    assert out.shape == (1, 6, DIM)
    # stash persists after the call (set-and-overwrite; cleared only by next call)
    assert pipe.dit.blocks[0].cross_attn.vlm_tokens is not None


def test_model_fn_threads_stage_mask() -> None:
    # v2 caches add `stage_mask`; model_fn must pass it to the connector so the
    # conditioning tokens reflect the prefill/post-gen views. v1 (no mask) still runs.
    pipe = _PipeStub(DIM, num_blocks=3, num_heads=HEADS)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0, 1])
    base = dict(hidden=torch.randn(3, 8, 16), token_region=torch.randint(0, 4, (8,)))
    x, context = torch.randn(1, 6, DIM), torch.randn(1, 5, DIM)
    out_v1 = pipe.model_fn(dit=pipe.dit, x=x, context=context, vlm_feature=dict(base))
    tok_v1 = pipe.dit.blocks[0].cross_attn.vlm_tokens.clone()
    feat_v2 = dict(base, stage_mask=torch.randint(1, 4, (8,)))
    out_v2 = pipe.model_fn(dit=pipe.dit, x=x, context=context, vlm_feature=feat_v2)
    tok_v2 = pipe.dit.blocks[0].cross_attn.vlm_tokens
    assert out_v1.shape == out_v2.shape == (1, 6, DIM)
    assert not torch.allclose(tok_v1, tok_v2)  # stage cue changed the conditioning tokens


def test_model_fn_suspended_skips_monitor_side_effects(tmp_path) -> None:
    # While the text-rescue probe runs, monitor._suspended must make model_fn a
    # no-op for the monitor: the forward still runs (branch applies the plan), but
    # the step counter does NOT advance and nothing is recorded — so the probe's
    # extra forwards can't corrupt the surrounding training step's metrics.
    from think_gen.instrumentation import ConditioningMonitor

    pipe = _PipeStub(DIM, num_blocks=3, num_heads=HEADS)
    mon = ConditioningMonitor(str(tmp_path), every=1, util_every=1)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0, 1], monitor=mon)
    feat = {"hidden": torch.randn(3, 8, 16), "token_region": torch.randint(0, 4, (8,))}
    kw = dict(dit=pipe.dit, x=torch.randn(1, 6, DIM), context=torch.randn(1, 5, DIM))

    pipe.model_fn(vlm_feature=dict(feat), **kw)  # normal step advances the counter
    assert mon.step_count == 1

    mon._suspended = True
    out = pipe.model_fn(vlm_feature=dict(feat), **kw)  # suspended: no tick
    assert mon.step_count == 1  # step did NOT advance
    assert out.shape == (1, 6, DIM)  # forward still produced output
    assert mon._in_forward is False  # never armed during suspension

    mon._suspended = False
    pipe.model_fn(vlm_feature=dict(feat), **kw)  # resumes advancing
    assert mon.step_count == 2


def test_null_plan_flag_bypasses_plan_without_dropping_key(tmp_path) -> None:
    # The probe nulls the plan via monitor._null_plan (NOT by popping the feature
    # key, which parse_extra_inputs needs). With the flag set, a forward WITH the
    # feature present must equal a forward with NO feature at all.
    from think_gen.instrumentation import ConditioningMonitor

    pipe = _PipeStub(DIM, num_blocks=3, num_heads=HEADS)
    mon = ConditioningMonitor(str(tmp_path), every=1, util_every=10_000)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0, 1], monitor=mon)
    feat = {"hidden": torch.randn(3, 8, 16), "token_region": torch.randint(0, 4, (8,))}
    x, context = torch.randn(1, 6, DIM), torch.randn(1, 5, DIM)

    mon._suspended = True  # probe context (no tick/record)
    with torch.no_grad():
        mon._null_plan = True
        out_nulled = pipe.model_fn(dit=pipe.dit, x=x, context=context, vlm_feature=dict(feat))
        mon._null_plan = False
        out_nofeat = pipe.model_fn(dit=pipe.dit, x=x, context=context)  # no plan at all
    assert torch.allclose(out_nulled, out_nofeat, atol=1e-6)


def test_drop_plan_flag_bypasses_plan_keeping_tensors() -> None:
    # The condition-dropout table nulls the plan by tagging the feature dict with
    # __drop_plan__ (KEEPING the tensors so DiffSynth's device transfer still works);
    # model_fn must treat that exactly like having no feature at all.
    pipe = _PipeStub(DIM, num_blocks=3, num_heads=HEADS)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0, 1])
    feat = {"hidden": torch.randn(3, 8, 16), "token_region": torch.randint(0, 4, (8,))}
    x, context = torch.randn(1, 6, DIM), torch.randn(1, 5, DIM)
    with torch.no_grad():
        out_drop = pipe.model_fn(
            dit=pipe.dit, x=x, context=context, vlm_feature={**feat, "__drop_plan__": True}
        )
        out_nofeat = pipe.model_fn(dit=pipe.dit, x=x, context=context)
    assert torch.allclose(out_drop, out_nofeat, atol=1e-6)
    assert pipe.dit.blocks[0].cross_attn.vlm_tokens is None  # branch fell back to baseline


class _FakeAnchor:
    """Minimal AnchorLosses stand-in: returns a grad-tracked scalar from the tokens."""

    def __init__(self) -> None:
        self.calls = 0
        self.last = {"total": 0.0}

    def compute(self, tokens, target_pooled, step):
        self.calls += 1
        return tokens.float().pow(2).mean()


def test_aux_loss_computed_once_and_popped() -> None:
    pipe = _PipeStub(DIM, num_blocks=2, num_heads=HEADS)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0])
    set_vlm_conditioning_trainable(pipe)
    cond = pipe.vlm_conditioner
    cond.anchor = _FakeAnchor()
    feat = {"hidden": torch.randn(3, 8, 16), "token_region": torch.randint(0, 4, (8,))}
    pipe.model_fn(
        dit=pipe.dit, x=torch.randn(1, 6, DIM), context=torch.randn(1, 5, DIM), vlm_feature=feat
    )
    aux = cond.pop_aux_loss()
    assert aux is not None and aux.requires_grad  # attached at the connector output
    assert cond.anchor.calls == 1
    assert cond.pop_aux_loss() is None  # cleared after pop (add-once)


def test_aux_loss_not_computed_under_no_grad_or_suspended(tmp_path) -> None:
    from think_gen.instrumentation import ConditioningMonitor

    pipe = _PipeStub(DIM, num_blocks=2, num_heads=HEADS)
    mon = ConditioningMonitor(str(tmp_path), every=1, util_every=10_000)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0], monitor=mon)
    set_vlm_conditioning_trainable(pipe)
    cond = pipe.vlm_conditioner
    cond.anchor = _FakeAnchor()
    feat = {"hidden": torch.randn(3, 8, 16), "token_region": torch.randint(0, 4, (8,))}
    kw = dict(dit=pipe.dit, x=torch.randn(1, 6, DIM), context=torch.randn(1, 5, DIM))

    with torch.no_grad():  # eval / probe forward -> no aux
        pipe.model_fn(vlm_feature=dict(feat), **kw)
    assert cond.pop_aux_loss() is None and cond.anchor.calls == 0

    mon._suspended = True  # rescue probe forward -> no aux
    pipe.model_fn(vlm_feature=dict(feat), **kw)
    assert cond.pop_aux_loss() is None and cond.anchor.calls == 0


def test_width_mismatch_raises() -> None:
    pipe = _PipeStub(DIM, num_blocks=2, num_heads=HEADS)
    bad = VLMWanConnector(d_vlm=16, n_tap_layers=3, d_dit=DIM + 4, num_heads=HEADS)
    with pytest.raises(ValueError):
        patch_wan_pipeline(pipe, bad, inject_layers=[0])


def test_conditioning_gradients_flow() -> None:
    pipe = _PipeStub(DIM, num_blocks=2, num_heads=HEADS)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0])
    set_vlm_conditioning_trainable(pipe)
    feat = {"hidden": torch.randn(3, 8, 16), "token_region": torch.randint(0, 4, (8,))}
    out = pipe.model_fn(
        dit=pipe.dit, x=torch.randn(1, 6, DIM), context=torch.randn(1, 5, DIM), vlm_feature=feat
    )
    # nudge out_vlm off zero so upstream grads flow in a single backward (at exact
    # zero-init there is a one-step warmup before connector/out_vlm-input grads appear)
    torch.nn.init.normal_(pipe.dit.blocks[0].cross_attn.out_vlm.weight, std=0.02)
    out = pipe.model_fn(
        dit=pipe.dit, x=torch.randn(1, 6, DIM), context=torch.randn(1, 5, DIM), vlm_feature=feat
    )
    out.pow(2).mean().backward()
    assert pipe.dit.blocks[0].cross_attn.out_vlm.weight.grad is not None
    assert pipe.dit.blocks[0].cross_attn.scale.grad is not None
    assert pipe.vlm_conditioner.connector.proj_w.grad is not None


# --------------------------------------------------------------------------- #
# freeze / trainable selection
# --------------------------------------------------------------------------- #
def test_trainable_selection_freezes_base_only() -> None:
    pipe = _PipeStub(DIM, num_blocks=3, num_heads=HEADS)
    patch_wan_pipeline(pipe, _connector(), inject_layers=[0])
    names = set_vlm_conditioning_trainable(pipe)
    params = dict(pipe.named_parameters())
    assert params["dit.blocks.0.cross_attn.orig.q.weight"].requires_grad is False  # base frozen
    assert params["dit.blocks.0.cross_attn.k_vlm.weight"].requires_grad is True  # new branch
    assert params["dit.blocks.0.cross_attn.out_vlm.weight"].requires_grad is True
    assert params["dit.blocks.0.cross_attn.scale"].requires_grad is True
    assert any(n.startswith("vlm_conditioner.connector.") for n in names)  # connector trainable
    assert all(params[n].requires_grad for n in names)
    assert params["dit.blocks.2.cross_attn.q.weight"].requires_grad is False  # un-injected frozen
