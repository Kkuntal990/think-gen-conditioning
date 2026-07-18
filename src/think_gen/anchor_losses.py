"""Anti-collapse anchor losses on the connector output (S2 Fix A).

The observed failure (``docs/connector-collapse-survey.md`` §1): trained through the
flow-matching MSE alone, the connector output ``c ∈ [B, N, d_dit]`` collapses to a
clip-invariant constant (``between_clip_cos → ~0.99``) — the global optimum of the
current objective when the plan is redundant with text+first-frame. The fix is a
loss that enters **upstream of the per-block gate** (so closing the gate cannot
cancel it) and makes the constant-output solution *infeasible*.

Attach point (``wan_patch.VLMConditioner.set_features``): the connector output
tokens, produced in the ``model_fn`` wrapper **outside** the checkpointed
``dit.blocks``. A loss on a per-block activation would be silently zeroed by
gradient checkpointing (its first forward runs with ``requires_grad=False``); the
connector output does not have that problem.

Three composable terms (recipe: ``docs/s2-fix-probes-plan.md`` §1), all fp32:

* **align** (REPA attraction): a 3-layer MLP head maps ``pool_N(c) → d_vlm`` and is
  pulled toward the clip's own pooled (centered) VLM cache feature — frozen,
  per-clip, kNN-90-100% discriminative — so a constant output has strictly positive
  loss. ``L_align = −cos(head(pool(c)), ℓ2norm(target))``.
* **disp** (dispersive InfoNCE-L2 repulsion vs an XBM FIFO queue): pushes distinct
  clips' pooled outputs apart, directly optimizing ``between_clip_cos`` down. Only
  enabled after ``warmup_steps`` (queue must fill first); computed over the filled
  slots. ``L_disp = log mean exp(−‖z − Q‖² / (D·τ))``.
* **vicreg** (variance hinge belt): guards the within-clip token-collapse axis.
  ``mean(relu(γ − sqrt(var(Z) + 1e-4)))`` over ``Z = c.reshape(B·N, d)``, one-sided.

``compute`` returns a single fp32 scalar and records its components in ``self.last``
for the monitor. It is ZeRO-2 safe (params replicated → compute on every rank).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class AnchorLosses(nn.Module):
    """Align + dispersive + VICReg anchor on the connector output tokens.

    Args:
        d_dit: connector output width (== WAN DiT dim).
        d_vlm: pooled VLM-cache target width (align head output dim).
        hidden: align MLP hidden width (3-layer, SiLU).
        lambda_align: weight on the alignment (attraction) term.
        lambda_disp: weight on the dispersive (repulsion) term.
        tau: dispersive temperature (scaled by ``d_dit``).
        vicreg_gamma: per-dim std floor for the variance hinge (healthy init std,
            not blindly 1 — see recipe).
        vicreg_weight: weight on the VICReg variance hinge (belt, small).
        warmup_steps: enable ``disp`` only after this many ``compute`` calls (XBM:
            let the queue fill first).
        queue_size: FIFO queue capacity ``Q`` of pooled outputs (fp32).
        normalize_disp: **S2 fix A1.** ℓ2-normalize the pooled output ``z`` and the
            queue entries before the dispersive distance, and drop the ``d_dit``
            temperature scaling (distances then live on the unit sphere, ``d² ∈
            [0,4]``). The raw (default) form is unbounded below and lowers itself by
            growing ``‖z‖``; under the connector's per-token out-LayerNorm the only
            way to grow ``‖z‖`` is to make the ``N`` tokens parallel, so raw disp pays
            for within-clip token collapse (``docs/within-clip-collapse-diagnosis.md``).
            Normalizing removes that norm lever — disp then optimizes purely the
            between-clip *angle*, which is what we want. (A2 = disp off = ``lambda_disp
            0``.)
    """

    def __init__(
        self,
        d_dit: int,
        d_vlm: int,
        hidden: int = 2048,
        lambda_align: float = 0.5,
        lambda_disp: float = 0.5,
        tau: float = 1.0,
        vicreg_gamma: float = 1.0,
        vicreg_weight: float = 0.16,
        warmup_steps: int = 1000,
        queue_size: int = 2048,
        normalize_disp: bool = False,
    ) -> None:
        super().__init__()
        self.d_dit = d_dit
        self.d_vlm = d_vlm
        self.lambda_align = lambda_align
        self.lambda_disp = lambda_disp
        self.tau = tau
        self.normalize_disp = normalize_disp
        self.vicreg_gamma = vicreg_gamma
        self.vicreg_weight = vicreg_weight
        self.warmup_steps = warmup_steps
        self.queue_size = queue_size
        self.head = nn.Sequential(
            nn.Linear(d_dit, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_vlm),
        )
        # XBM-style plain FIFO queue of pooled outputs (fp32); rebuilt fresh on
        # process restart (not saved — export_trainable_state_dict keeps only params).
        self.register_buffer("queue", torch.zeros(queue_size, d_dit))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.long))
        self.last: dict[str, float] = {}

    @staticmethod
    def _pool(tokens: torch.Tensor) -> torch.Tensor:
        """Pool the ``N`` connector tokens ``[B, N, d]`` → ``[B, d]`` (mean over N)."""
        return tokens.mean(dim=1)

    @torch.no_grad()
    def _enqueue(self, z: torch.Tensor) -> None:
        """Append detached pooled outputs ``z`` ``[B, d]`` to the FIFO queue."""
        b = int(z.shape[0])
        ptr_buf = self.get_buffer("queue_ptr")
        filled_buf = self.get_buffer("queue_filled")
        q = self.get_buffer("queue")
        ptr = int(ptr_buf.item())
        cap = self.queue_size
        for i in range(b):
            q[(ptr + i) % cap] = z[i]
        ptr_buf[0] = (ptr + b) % cap
        filled_buf[0] = min(cap, int(filled_buf.item()) + b)

    def compute(self, tokens: torch.Tensor, target_pooled: torch.Tensor, step: int) -> torch.Tensor:
        """Return the fp32 anchor loss for one batch of connector tokens.

        Args:
            tokens: connector output ``[B, N, d_dit]`` (grad-tracked).
            target_pooled: pooled centered VLM feature ``[B, d_vlm]`` (frozen).
            step: current training step (gates the dispersive term via warmup).

        Records the per-term values in ``self.last`` (detached floats).
        """
        # Run the matmuls in the head's own param dtype: under DeepSpeed bf16 the
        # module (head Linears + queue buffer) is cast to bf16 at prepare time, so
        # a blanket ``.float()`` here would feed an fp32 tensor into a bf16 Linear
        # (dtype-mismatch crash at step 0). Only the scalar reductions are upcast.
        p_dtype = next(self.head.parameters()).dtype
        z = self._pool(tokens).to(p_dtype)  # [B, d_dit]
        target = target_pooled.to(p_dtype)  # [B, d_vlm]

        # align (attraction to the clip's own VLM feature)
        head_out = self.head(z)
        target_n = F.normalize(target, dim=-1)
        align = -(F.cosine_similarity(head_out, target_n, dim=-1).mean())

        # disp (repulsion vs the queue) — only after warmup, over filled slots
        disp = align.new_zeros(())
        filled = int(self.get_buffer("queue_filled").item())
        if step >= self.warmup_steps and filled > 0:
            q_used = self.get_buffer("queue")[:filled].detach().to(p_dtype)  # [M, d_dit]
            if self.normalize_disp:
                # A1: repel on the unit sphere. ℓ2-normalize both sides so distance
                # depends only on angle (d² ∈ [0,4]); no d_dit scaling — growing ‖z‖
                # gives zero reward, so the within-clip token-collapse shortcut is gone.
                zc = F.normalize(z, dim=-1)
                qc = F.normalize(q_used, dim=-1)
                d2 = torch.cdist(zc, qc).pow(2)  # [B, M]
                a = -d2 / self.tau
            else:
                d2 = torch.cdist(z, q_used).pow(2)  # [B, M]
                a = -d2 / (self.d_dit * self.tau)
            # log mean exp = logsumexp - log(count) (numerically stable)
            disp = torch.logsumexp(a.reshape(-1), dim=0) - math.log(a.numel())

        # vicreg variance hinge (within-clip token diversity belt), one-sided
        z_tok = tokens.reshape(-1, tokens.shape[-1]).to(p_dtype)  # [B*N, d_dit]
        std = torch.sqrt(z_tok.var(dim=0, unbiased=False) + 1e-4)
        vicreg = torch.relu(self.vicreg_gamma - std).mean()

        # enqueue AFTER computing disp so a clip never repels itself
        self._enqueue(z.detach())

        # upcast the scalar terms to fp32 so the returned aux loss is fp32 regardless
        # of the compute dtype (the flow-matching loss casts it back as needed).
        align = align.float()
        disp = disp.float()
        vicreg = vicreg.float()
        total = self.lambda_align * align + self.lambda_disp * disp + self.vicreg_weight * vicreg
        self.last = {
            "align": float(align.detach()),
            "disp": float(disp.detach()),
            "vicreg": float(vicreg.detach()),
            "total": float(total.detach()),
        }
        return total
