"""Tests for the S2 anti-collapse anchor losses (align + dispersive + VICReg)."""

from __future__ import annotations

import torch

from think_gen.anchor_losses import AnchorLosses

D_DIT, D_VLM, N = 12, 16, 5


def _tokens(b: int, n: int, spread: float, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(b, n, D_DIT, generator=g) * spread
    t.requires_grad_(True)
    return t


def _disp_for(probe: torch.Tensor, *, normalize: bool, seed: int = 3) -> float:
    """Prime a queue with random pooled vectors, then read disp for ``probe``."""
    a = AnchorLosses(
        D_DIT,
        D_VLM,
        hidden=32,
        lambda_align=0.0,
        lambda_disp=1.0,
        vicreg_weight=0.0,
        warmup_steps=0,
        queue_size=8,
        normalize_disp=normalize,
    )
    g = torch.Generator().manual_seed(seed)
    a.get_buffer("queue").copy_(torch.randn(8, D_DIT, generator=g))
    a.get_buffer("queue_filled")[0] = 8
    target = torch.zeros(probe.shape[0], D_VLM)
    a.compute(probe.reshape(probe.shape[0], 1, D_DIT), target, step=1)
    return a.last["disp"]


def test_angular_disp_is_scale_invariant_but_raw_is_not() -> None:
    # A1's whole point: normalized disp depends only on direction, so scaling the
    # pooled output (the within-clip-collapse "norm lever") changes NOTHING. Raw disp
    # DOES change with scale (that is the shortcut it rewards).
    z = torch.randn(4, D_DIT, generator=torch.Generator().manual_seed(1))
    assert _disp_for(z, normalize=True) == _disp_for(z * 7.0, normalize=True)
    assert _disp_for(z, normalize=False) != _disp_for(z * 7.0, normalize=False)


def test_angular_disp_still_penalizes_proximity() -> None:
    # Removing the norm lever must NOT remove the between-clip repulsion: a probe near
    # the queue directions must still score higher (worse) than one pointing away.
    g = torch.Generator().manual_seed(3)
    q0 = torch.randn(1, D_DIT, generator=g)
    near = q0.expand(2, D_DIT).clone()
    far = (-q0).expand(2, D_DIT).clone()
    assert _disp_for(near, normalize=True) > _disp_for(far, normalize=True)


def test_compute_returns_scalar_and_backprops() -> None:
    a = AnchorLosses(D_DIT, D_VLM, hidden=32, warmup_steps=1000)
    tokens = _tokens(2, N, 1.0)
    target = torch.randn(2, D_VLM)
    loss = a.compute(tokens, target, step=0)
    assert loss.shape == ()  # 0-dim scalar
    assert loss.requires_grad
    loss.backward()
    assert tokens.grad is not None  # grad reaches the connector output
    # the align MLP head is trained through the aux loss
    assert any(p.grad is not None for p in a.head.parameters())
    assert set(a.last) == {"align", "disp", "vicreg", "total"}


def test_collapsed_batch_has_higher_loss_than_diverse() -> None:
    # Isolate the anti-collapse terms (vicreg dominant here): a constant batch has
    # near-zero token variance -> the variance hinge fires; a diverse batch clears it.
    a = AnchorLosses(
        D_DIT,
        D_VLM,
        hidden=32,
        lambda_align=0.0,
        lambda_disp=0.0,
        vicreg_weight=1.0,
        vicreg_gamma=1.0,
        warmup_steps=1000,
    )
    target = torch.randn(3, D_VLM)
    collapsed = torch.ones(3, N, D_DIT, requires_grad=True) * 0.5  # all identical
    diverse = _tokens(3, N, 3.0, seed=1)
    loss_collapsed = float(a.compute(collapsed, target, step=0).detach())
    loss_diverse = float(a.compute(diverse, target, step=0).detach())
    assert loss_collapsed > loss_diverse


def test_queue_warmup_gates_dispersive_term() -> None:
    # disp must be exactly 0 before warmup (queue not trusted yet), nonzero after —
    # once the queue holds at least one (distinct) entry.
    hot = AnchorLosses(D_DIT, D_VLM, hidden=32, warmup_steps=0)
    cold = AnchorLosses(D_DIT, D_VLM, hidden=32, warmup_steps=100)
    tgt = torch.randn(1, D_VLM)
    # prime both queues with one entry, then evaluate a distinct second batch
    hot.compute(_tokens(1, N, 1.0, seed=2), tgt, step=0)
    cold.compute(_tokens(1, N, 1.0, seed=2), tgt, step=0)
    hot.compute(_tokens(1, N, 1.0, seed=3), tgt, step=1)
    cold.compute(_tokens(1, N, 1.0, seed=3), tgt, step=1)
    assert hot.last["disp"] != 0.0  # warmup passed + queue filled -> active
    assert cold.last["disp"] == 0.0  # step 1 < warmup 100 -> gated off


def test_vicreg_hinge_is_one_sided() -> None:
    a = AnchorLosses(D_DIT, D_VLM, hidden=32, vicreg_gamma=1.0, warmup_steps=1000)
    tgt = torch.randn(2, D_VLM)
    # per-dim std well above gamma -> hinge saturates to 0
    a.compute(_tokens(2, N, 5.0, seed=4), tgt, step=0)
    assert a.last["vicreg"] == 0.0
    # per-dim std well below gamma -> positive penalty
    a.compute(_tokens(2, N, 0.01, seed=5), tgt, step=0)
    assert a.last["vicreg"] > 0.0


def test_dispersive_penalizes_proximity_to_queue() -> None:
    # disp is the primary optimizer of between_clip_cos: it must be HIGHER (worse,
    # to be minimized) when a batch pools NEAR the queue entries than when it pools
    # FAR from them. A sign-flip that rewards proximity would drive collapse and
    # must fail this test.
    tgt = torch.randn(4, D_VLM)
    queue_batch = _tokens(4, N, 1.0, seed=10)

    def _disp_against_primed_queue(probe: torch.Tensor) -> float:
        a = AnchorLosses(
            D_DIT,
            D_VLM,
            hidden=32,
            lambda_align=0.0,
            lambda_disp=1.0,
            vicreg_weight=0.0,
            warmup_steps=0,
        )
        a.compute(queue_batch.detach().clone().requires_grad_(True), tgt, step=0)  # prime
        a.compute(probe, tgt, step=1)  # measure against the primed queue
        return a.last["disp"]

    near = queue_batch.detach().clone().requires_grad_(True)  # pools onto the queue
    far = (queue_batch.detach() + 100.0).clone().requires_grad_(True)  # pools far away
    assert _disp_against_primed_queue(near) > _disp_against_primed_queue(far)


def test_align_rewards_correlation_with_target() -> None:
    # align must be LOWER (more negative / better) when the head output is aligned
    # with the target than when it is anti-aligned. Flipping the sign on align would
    # push the connector AWAY from its own VLM feature and pass a naive suite.
    a = AnchorLosses(
        D_DIT,
        D_VLM,
        hidden=32,
        lambda_align=1.0,
        lambda_disp=0.0,
        vicreg_weight=0.0,
        warmup_steps=1000,
    )
    tokens = _tokens(2, N, 1.0, seed=11)
    with torch.no_grad():
        head_out = a.head(a._pool(tokens))  # [B, D_VLM]
    a.compute(tokens, head_out.clone(), step=0)
    align_correlated = a.last["align"]
    a.compute(tokens, -head_out.clone(), step=0)
    align_anticorrelated = a.last["align"]
    assert align_correlated < align_anticorrelated


def test_queue_enqueue_wraps_and_tracks_fill() -> None:
    a = AnchorLosses(D_DIT, D_VLM, hidden=32, queue_size=4, warmup_steps=0)
    tgt = torch.randn(3, D_VLM)
    a.compute(_tokens(3, N, 1.0, seed=6), tgt, step=0)
    assert int(a.queue_filled.item()) == 3
    a.compute(_tokens(3, N, 1.0, seed=7), tgt, step=1)
    assert int(a.queue_filled.item()) == 4  # capped at queue_size
    assert int(a.queue_ptr.item()) == 2  # (3 + 3) % 4
