"""Tests for the S2 forward-wrap: anchor aux loss + the load-bearing keep-alive.

The keep-alive is what stops a plan-null bridge step (frozen DiT, connector
bypassed, no aux) from producing a loss with ``requires_grad=False`` — which would
crash ``backward()`` within the first steps of every cond_dropout run.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from think_gen.train_support import wrap_forward_with_aux


def test_keepalive_restores_grad_path_on_frozen_loss() -> None:
    # Simulate a plan-null bridge step: the original forward returns a loss with NO
    # grad_fn (all contributing params frozen).
    def orig_forward(data):  # noqa: ANN001, ANN202
        return torch.tensor(2.5)  # requires_grad=False, no grad_fn

    ka = torch.nn.Parameter(torch.randn(4))  # a VLM-side trainable param
    model = SimpleNamespace(forward=orig_forward)
    wrap_forward_with_aux(model, conditioner=None, keepalive_params=[ka])

    loss = model.forward({})
    assert loss.requires_grad  # keep-alive re-attached a grad path
    assert torch.allclose(loss.detach(), torch.tensor(2.5))  # value unchanged
    loss.backward()
    assert ka.grad is not None  # param participates (symmetric under ZeRO-2)
    assert int(torch.count_nonzero(ka.grad)) == 0  # contributes exactly zero gradient


def test_keepalive_skips_frozen_params() -> None:
    def orig_forward(data):  # noqa: ANN001, ANN202
        return torch.tensor(1.0)

    trainable = torch.nn.Parameter(torch.randn(3))
    frozen = torch.nn.Parameter(torch.randn(3), requires_grad=False)
    model = SimpleNamespace(forward=orig_forward)
    wrap_forward_with_aux(model, conditioner=None, keepalive_params=[trainable, frozen])

    loss = model.forward({})
    assert loss.requires_grad
    loss.backward()
    assert trainable.grad is not None
    assert frozen.grad is None  # never entered the graph


def test_aux_loss_added_and_popped_once() -> None:
    aux_param = torch.nn.Parameter(torch.tensor(0.5))

    class _Cond:
        def __init__(self) -> None:
            self.calls = 0

        def pop_aux_loss(self):  # noqa: ANN202
            self.calls += 1
            return aux_param * 2.0 if self.calls == 1 else None

    def orig_forward(data):  # noqa: ANN001, ANN202
        return torch.zeros((), requires_grad=True) + 1.0  # base loss = 1.0, has grad_fn

    cond = _Cond()
    model = SimpleNamespace(forward=orig_forward)
    wrap_forward_with_aux(model, conditioner=cond, keepalive_params=None)

    loss1 = model.forward({})
    assert torch.allclose(loss1.detach(), torch.tensor(2.0))  # 1.0 + 0.5*2
    loss2 = model.forward({})
    assert torch.allclose(loss2.detach(), torch.tensor(1.0))  # aux popped -> None


def test_no_conditioner_no_keepalive_is_passthrough() -> None:
    def orig_forward(data):  # noqa: ANN001, ANN202
        return torch.tensor(3.0, requires_grad=True)

    model = SimpleNamespace(forward=orig_forward)
    wrap_forward_with_aux(model, conditioner=None, keepalive_params=None)
    loss = model.forward({})
    assert torch.allclose(loss.detach(), torch.tensor(3.0))
