"""Shared, import-light training-path helpers (S2 recipe plumbing).

Reused by both ``scripts/train/train_vlm_cond.py`` (the real run) and
``scripts/train/overfit_vlm_cond.py`` (the validation harness) so the two exercise
the *same* condition-dropout table, image-null seam, param-group weight-decay
split, and aux-loss forward wrap.

Kept **stub-importable** (stdlib only at module top, no torch/transformers/
diffsynth): the classes/functions duck-type the objects they operate on, and the
one place that touches tensor dtype does so through attributes only. This keeps the
pure-Python test suite laptop-runnable. Everything here is module-level so the
dataset wrapper pickles for the clean-resume spawn DataLoader workers.
"""

from __future__ import annotations

from typing import Any

# Condition-dropout table (docs/s2-fix-probes-plan.md §2). Each row is
# ((keep_text, keep_image, keep_plan), probability). Marginals: text 64%,
# image 58%, plan 75%. Deliberately Composer-shaped (aggressive on the strong
# text/image conditions) to break redundancy; the plan-only cell (0,0,1) is the
# forcing cell and must never be removed. This is the DEFAULT training setting,
# not an experiment arm.
DEFAULT_COND_DROPOUT_TABLE: list[tuple[tuple[int, int, int], float]] = [
    ((1, 1, 1), 0.30),  # keep-all: the deployment task
    ((0, 0, 1), 0.20),  # plan-only: the forcing cell (plan is the sole evidence)
    ((1, 0, 1), 0.15),  # text+plan: plan must supply visual grounding
    ((1, 1, 0), 0.15),  # text+image: no-plan competence + null-plan stats
    ((0, 1, 1), 0.10),  # image+plan: plan must supply task semantics
    ((1, 0, 0), 0.04),  # text-only: keeps T2V mode alive
    ((0, 1, 0), 0.03),  # image-only: completes the CFG lattice
    ((0, 0, 0), 0.03),  # drop-all: unconditional prior
]

# Recalibrated table for the reasoning-only connector (THINK-region-only plan). The
# THINK region is the last ~38% of tokens = late reasoning + committed answer (both
# ARE tapped; see conditioning.REASONING_REGIONS). With the plan re-scoped from all
# tokens to this reasoning+answer set, the plan is made the *dominant* condition: the
# plan-only forcing cell is 0.10 (2x the default recipe's — a reasoning-only plan is
# the sole evidence there, and we accept the poor renders on those samples for the
# forcing signal) and the plan marginal (0.70) exceeds text/image (0.65 each), so the
# DiT is pushed to actually use the plan rather than lean on the redundant image/text
# that muted it before. The no-plan competence cell (text+image) is held at 0.15 for
# baseline TI2V + null-plan gate stats; small tails (0.05 each) keep the full CFG
# lattice populated. Marginals: text 65%, image 65%, plan 70%.
REASONING_V1_COND_DROPOUT_TABLE: list[tuple[tuple[int, int, int], float]] = [
    ((1, 1, 1), 0.30),  # keep-all: the deployment task
    ((1, 0, 1), 0.15),  # text+plan: plan must supply visual grounding
    ((0, 1, 1), 0.15),  # image+plan: plan must supply task semantics
    ((1, 1, 0), 0.15),  # text+image: no-plan competence + null-plan stats
    ((0, 0, 1), 0.10),  # plan-only: the forcing cell (plan is the sole evidence)
    ((1, 0, 0), 0.05),  # text-only: keeps T2V mode alive
    ((0, 1, 0), 0.05),  # image-only: completes the CFG lattice
    ((0, 0, 0), 0.05),  # drop-all: unconditional prior
]

# Inference-aligned table (docs/failure-analysis-vlmcond-2026-07.md). The conditioned
# eval runs a 2-axis nested plan-CFG over (text, plan) with the IMAGE pinned in every
# forward (Wan TI2V has no image-absent inference mode). So the sampler only ever
# evaluates three condition cells: (1,1,1) [text+image+plan], (1,1,0) [the plan-delta
# base], and (0,1,0) [the CFG negative/uncond anchor, image-only]. This table puts mass
# ONLY on those three — image is NEVER dropped, and there are no plan-without-image or
# forcing cells (the never-visited modes that diluted the rv1/default budget and never
# helped at deployment). It is deliberately WITHOUT an anti-mute forcing cell: paired
# with the trainable LoRA backbone this is a clean test of whether cell-alignment alone
# (no dilution) avoids the regression, accepting the redundancy-driven mute risk.
# Weighted toward keep-all (deployment + plan-present) with a minimal negative-control
# anchor. Marginals: text 0.95, image 1.00, plan 0.60.
ALIGNED_COND_DROPOUT_TABLE: list[tuple[tuple[int, int, int], float]] = [
    ((1, 1, 1), 0.60),  # keep-all: deployment task + the v(T,I,P) plan term
    ((1, 1, 0), 0.35),  # text+image, no plan: the v(T,I,∅P) base of the plan-delta
    ((0, 1, 0), 0.05),  # image-only: the CFG negative/unconditional anchor (minimal)
]

# Named registry of condition-dropout tables. 'default' is the running-baseline
# behavior (aliases DEFAULT_COND_DROPOUT_TABLE — do NOT change its values);
# 'rv1' is the recalibrated reasoning-only table; 'aligned' is the inference-aligned
# table (image never dropped, only the three sampler-visited cells). Callers select by
# name and fall back to 'default' so a run passing no table flag stays byte-identical.
COND_DROPOUT_TABLES: dict[str, list[tuple[tuple[int, int, int], float]]] = {
    "default": DEFAULT_COND_DROPOUT_TABLE,
    "rv1": REASONING_V1_COND_DROPOUT_TABLE,
    "aligned": ALIGNED_COND_DROPOUT_TABLE,
}


def validate_cond_dropout_table(
    table: list[tuple[tuple[int, int, int], float]],
) -> None:
    """Raise ``ValueError`` if ``table`` is not a well-formed dropout table.

    A valid table is a list of ``((keep_text, keep_image, keep_plan), prob)`` rows
    where every cell is a 3-tuple of 0/1, every prob is >= 0, and the probs sum to
    1.0 (abs tol 1e-6). Called before a table is used so a mis-typed custom/named
    table fails loudly at launch rather than silently skewing the sampling.
    """
    if not table:
        raise ValueError("cond-dropout table is empty")
    total = 0.0
    for row in table:
        try:
            cell, prob = row
        except (TypeError, ValueError):
            raise ValueError(f"cond-dropout row is not a (cell, prob) pair: {row!r}") from None
        if not isinstance(cell, (tuple, list)) or len(cell) != 3:
            raise ValueError(f"cond-dropout cell must be a 3-tuple, got {cell!r}")
        for x in cell:
            if x not in (0, 1):
                raise ValueError(f"cond-dropout cell entries must be 0/1, got {cell!r}")
        if prob < 0:
            raise ValueError(f"cond-dropout prob must be >= 0, got {prob!r} for cell {cell!r}")
        total += float(prob)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"cond-dropout probs must sum to 1.0 (abs tol 1e-6), got {total!r}")


def _cell_label(cell: tuple[int, int, int]) -> str:
    """Human-readable label for a (keep_text, keep_image, keep_plan) cell."""
    names = ("text", "image", "plan")
    present = [n for n, k in zip(names, cell) if k]
    if len(present) == 3:
        return "keep-all"
    if not present:
        return "drop-all"
    if len(present) == 1:
        return f"{present[0]}-only"
    return "+".join(present)


def describe_cond_dropout_table(
    table: list[tuple[tuple[int, int, int], float]],
    name: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-able summary of a dropout table for stdout/JSONL/wandb logging.

    Shape::

        {
          "name": <str|None>,
          "cells": [{"keep": [t, i, p], "label": <str>, "prob": <float>}, ...],
          "marginals": {"text_present": <float>, "image_present": <float>,
                        "plan_present": <float>},
          "total": <float>,
        }

    Marginals/total are rounded to 6 dp so the logged record reads cleanly; per-cell
    probs are passed through verbatim from ``table``.
    """
    cells = [
        {
            "keep": [int(cell[0]), int(cell[1]), int(cell[2])],
            "label": _cell_label(tuple(cell)),  # type: ignore[arg-type]
            "prob": prob,
        }
        for cell, prob in table
    ]
    marginals = {
        "text_present": round(sum(p for (t, _, _), p in table if t), 6),
        "image_present": round(sum(p for (_, i, _), p in table if i), 6),
        "plan_present": round(sum(p for (_, _, pl), p in table if pl), 6),
    }
    return {
        "name": name,
        "cells": cells,
        "marginals": marginals,
        "total": round(sum(p for _, p in table), 6),
    }


# Sentinel key added to the (already-loaded) vlm_feature dict to null the plan for
# a sample while KEEPING its tensors, so DiffSynth's transfer_data_to_device still
# moves them; wan_patch.model_fn treats it as the null-plan bypass.
DROP_PLAN_KEY = "__drop_plan__"
# Per-sample flag added to the data dict to null the image condition; the
# parse_extra_inputs override drops input_image when it is set.
DROP_IMAGE_KEY = "_drop_image"


def _truthy_flag(val: Any) -> bool:
    """Interpret a per-sample bool flag that may have been collated.

    With per-GPU batch 1 the flag can arrive as a plain ``bool``, a 1-element list
    ``[True]``, or a tensor ``tensor([True])`` — normalize all three.
    """
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    # list/tuple from a naive collate
    if isinstance(val, (list, tuple)):
        return any(_truthy_flag(v) for v in val)
    # tensor (or numpy scalar): fall back to bool() of any element
    try:
        if hasattr(val, "numel"):
            if val.numel() == 0:
                return False
            return bool(val.reshape(-1)[0].item())
        return bool(val)
    except Exception:  # pragma: no cover - defensive
        return False


class CondDropoutDataset:
    """Wrap a dataset so each item is masked per the condition-dropout table.

    Per ``__getitem__`` one of the 8 ``(keep_text, keep_image, keep_plan)`` cells is
    sampled and applied to a **copy** of the base item (the base is never mutated):

    * text null → ``d["prompt"] = ""`` (umT5 empty/negative embedding).
    * plan null → ``d["vlm_feature"] = {**feat, __drop_plan__: True}`` (tensors kept
      so device transfer still works; the model_fn bypass reads the flag).
    * image null → ``d["_drop_image"] = True`` (the parse_extra_inputs override then
      omits ``input_image`` → an in-distribution pure-T2V sample for TI2V-5B).

    Sampling is a pure function of ``(seed, epoch, item index)``. That is important
    for exact checkpoint resume: skipping the already-consumed prefix must reproduce
    the same masks for the remaining samples regardless of worker count, prefetch
    timing, or unrelated RNG draws. Module-level + picklable for spawn DataLoader
    workers. Non-dict items pass through untouched.
    """

    def __init__(
        self,
        base: Any,
        table: list[tuple[tuple[int, int, int], float]] | None = None,
        seed: int = 42,
    ) -> None:
        self.base = base
        self.table = list(table) if table is not None else list(DEFAULT_COND_DROPOUT_TABLE)
        self.seed = int(seed)
        self.epoch = 0
        # Precompute cumulative thresholds for O(cells) sampling.
        self._cum: list[float] = []
        acc = 0.0
        for _, p in self.table:
            acc += p
            self._cum.append(acc)

    def __len__(self) -> int:
        return len(self.base)

    @staticmethod
    def _splitmix64(value: int) -> int:
        """Return a stable 64-bit mix (unlike Python's process-randomized hash)."""
        mask = (1 << 64) - 1
        value = (value + 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return (value ^ (value >> 31)) & mask

    def set_epoch(self, epoch: int) -> None:
        """Select the deterministic mask stream for an epoch."""
        self.epoch = int(epoch)
        set_base_epoch = getattr(self.base, "set_epoch", None)
        if set_base_epoch is not None:
            set_base_epoch(epoch)

    def _sample_cell(self, index: int) -> tuple[int, int, int]:
        # Distinct odd constants keep seed/epoch/index from collapsing into the same
        # stream. Use the top 53 bits so the conversion has exactly float64 precision.
        key = (
            (self.seed & ((1 << 64) - 1))
            ^ ((self.epoch + 1) * 0xD1B54A32D192ED03)
            ^ ((int(index) + 1) * 0x94D049BB133111EB)
        )
        unit = (self._splitmix64(key) >> 11) * (1.0 / (1 << 53))
        r = unit * self._cum[-1]
        for (cell, _), cum in zip(self.table, self._cum):
            if r < cum:
                return cell
        return self.table[-1][0]

    def __getitem__(self, i: int) -> Any:
        d = self.base[i]
        if not isinstance(d, dict):
            return d
        keep_text, keep_image, keep_plan = self._sample_cell(i)
        d = dict(d)
        if not keep_text and "prompt" in d:
            d["prompt"] = ""
        if not keep_plan and isinstance(d.get("vlm_feature"), dict):
            d["vlm_feature"] = {**d["vlm_feature"], DROP_PLAN_KEY: True}
        if not keep_image:
            d[DROP_IMAGE_KEY] = True
        return d

    def __getattr__(self, name: str) -> Any:
        # Delegate dataset-protocol attributes (e.g. load_from_cache) to the base,
        # reading from __dict__ to avoid recursion during a half-built unpickle.
        try:
            base = self.__dict__["base"]
        except KeyError:  # pragma: no cover - only during unpickle
            raise AttributeError(name) from None
        return getattr(base, name)


def build_param_groups(model: Any, base_weight_decay: float = 0.0) -> list[dict[str, Any]]:
    """Split trainable params into decay / no-decay AdamW groups (hygiene).

    The DiffSynth runner builds ``AdamW(model.trainable_modules(), lr, weight_decay
    =0.01)`` — one group over everything. Returning param groups here excludes the
    LayerScale ``scale``, all norm gains, and biases from weight decay (standard
    timm/minGPT convention): once the connector collapses, wd is the only remaining
    force on the gate, so decaying it is actively harmful.

    The no-decay group is emitted with an explicit ``weight_decay: 0.0``; the decay
    group inherits the optimizer's default (0.01) unless ``base_weight_decay`` is
    set. AdamW accepts this list-of-dicts form directly.
    """
    decay: list[Any] = []
    no_decay: list[Any] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = (
            name.endswith(".bias")
            or name.endswith(".scale")
            or ("norm" in lname and name.endswith(".weight"))
        )
        (no_decay if is_no_decay else decay).append(p)
    groups: list[dict[str, Any]] = []
    if decay:
        g: dict[str, Any] = {"params": decay}
        if base_weight_decay:
            g["weight_decay"] = base_weight_decay
        groups.append(g)
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def install_image_dropout(model: Any, monitor: Any = None) -> None:
    """Bind a ``parse_extra_inputs`` override that omits ``input_image`` when flagged.

    DiffSynth's ``WanTrainingModule.parse_extra_inputs(data, ...)`` returns the
    shared-input dict (which normally carries ``input_image`` from the target's
    first frame). When the per-sample ``_drop_image`` flag is set we drop that key,
    so ``WanVideoUnit_ImageEmbedderFused`` returns ``{}`` → an in-distribution
    pure-T2V sample. Also best-effort records the (T,I,P) dropout cell on the
    monitor for stratification (never raises into training).
    """
    orig_parse = model.parse_extra_inputs

    def parse_extra_inputs(data: Any, *args: Any, **kwargs: Any) -> Any:
        inputs = orig_parse(data, *args, **kwargs)
        drop_image = isinstance(data, dict) and _truthy_flag(data.get(DROP_IMAGE_KEY))
        if drop_image and isinstance(inputs, dict):
            inputs.pop("input_image", None)
        if monitor is not None and isinstance(data, dict):
            try:  # stratification only — must never crash training
                monitor.record_dropout_cell(_infer_cell(data))
            except Exception:  # pragma: no cover - defensive
                pass
        return inputs

    model.parse_extra_inputs = parse_extra_inputs


def _prompt_is_empty(prompt: Any) -> bool:
    if prompt is None:
        return True
    if isinstance(prompt, str):
        return prompt == ""
    if isinstance(prompt, (list, tuple)):
        return len(prompt) > 0 and all(_prompt_is_empty(p) for p in prompt)
    return False


def _infer_cell(data: dict) -> tuple[int, int, int]:
    """Reconstruct the (keep_text, keep_image, keep_plan) cell from a data dict."""
    keep_text = 0 if _prompt_is_empty(data.get("prompt")) else 1
    keep_image = 0 if _truthy_flag(data.get(DROP_IMAGE_KEY)) else 1
    feat = data.get("vlm_feature")
    keep_plan = 0 if (isinstance(feat, dict) and _truthy_flag(feat.get(DROP_PLAN_KEY))) else 1
    return keep_text, keep_image, keep_plan


def wrap_forward_with_aux(
    model: Any, conditioner: Any = None, keepalive_params: Any = None
) -> None:
    """Wrap ``model.forward`` to add the aux (anchor) loss + a zero keep-alive.

    The DiffSynth runner computes ``loss = model(data)`` (the FlowMatchSFTLoss). We
    call the original forward, then:

    1. If a ``conditioner`` is given, pop the compute-once anchor scalar it stashed
       during its connector forward (seam: attached at the connector output, outside
       the checkpointed DiT blocks) and add it. Popping clears it so it is added
       exactly once per step; no-op when no aux was produced (eval / null-plan / no
       anchor).
    2. If ``keepalive_params`` is given, add ``0.0 * Σ p.sum()`` over them. This is
       load-bearing for the condition-dropout recipe: on a **plan-null** sample the
       connector is bypassed and no aux runs, so in **bridge** mode (frozen DiT) the
       loss would otherwise depend on *no* trainable param → ``requires_grad=False``
       → ``backward()`` crashes within the first steps (~25% of samples null the
       plan). The keep-alive keeps every VLM-side trainable param in the graph on
       every rank/step, so the loss always has a grad path (backward is safe) and
       cross-rank participation stays symmetric under DeepSpeed ZeRO-2. It adds
       exactly 0 to the loss value and 0 to every gradient.
    """
    orig_forward = model.forward
    ka = (
        [p for p in keepalive_params if getattr(p, "requires_grad", False)]
        if keepalive_params
        else []
    )

    def forward_with_aux(data: Any, *args: Any, **kwargs: Any) -> Any:
        loss = orig_forward(data, *args, **kwargs)
        if conditioner is not None:
            aux = conditioner.pop_aux_loss()
            if aux is not None:
                loss = loss + aux.to(loss.dtype)
        if ka:
            keep = None
            for p in ka:
                s = p.sum()
                keep = s if keep is None else keep + s
            if keep is not None:
                loss = loss + 0.0 * keep.to(loss.dtype)
        return loss

    model.forward = forward_with_aux
