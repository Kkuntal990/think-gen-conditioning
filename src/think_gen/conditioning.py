"""Shared config for VLM→WAN conditioning (Approach B).

This module is the single source of truth for the *VLM side* of the experiment:

* the **planning prompt** we feed the frozen VLM (Qwen3-VL-8B-Thinking) given a
  VBVR ``first_frame`` + ``prompt``, with ablation variants;
* the **tap-layer policy** — which decoder layers' hidden states we cache — kept
  as a policy resolved against the model's real ``num_hidden_layers`` at runtime
  (so no layer index is hard-coded to a guessed depth);
* the **on-disk cache schema** the extractor writes and the connector reads.

It is deliberately dependency-light (no ``torch``/``transformers`` import at
module load) so it can be unit-tested on a laptop. See
``docs/vlm-wan-conditioning-plan.md`` §5 for the design rationale and the
ThinkJEPA / conditioning-literature priors behind these defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # torch is import-light-guarded: type hints only, never at runtime
    import torch

# --------------------------------------------------------------------------- #
# 1. The planning prompt (and ablation variants)
# --------------------------------------------------------------------------- #
#
# Provenance (this exact wording is ours; a 3-agent literature sweep — 2026-06,
# logged in docs/vlm-wan-conditioning-plan.md §5a — found no canonical "planning
# prompt for video generation"; methods disagree on the plan's representation).
# We synthesized it from three sources:
#   * ThinkJEPA (2603.22281) gives the *mechanism* (frozen VLM, multi-layer
#     hidden states) but NOT the prompt: its real prompt is literally
#     "Describe this video." over ~32 *observed* frames. We see only the FIRST
#     frame, so we must INVERT that — plan the unseen trajectory, not describe it.
#   * The *structure* mirrors embodied/world-model planners: Inner Monologue
#     (2207.05608) "Goal state is […]" + ordered actions; VLM-TAMP (2410.02193)
#     "a goal, the context, an image of the scene, and any planning constraints";
#     LLM+P (2304.11477) explicit goal-state.
#   * Each clause targets a VBVR-scored dimension: final-state accuracy (~0.35),
#     path/constraint validity, scene consistency ("controllability before
#     reasoning").
# Because we tap CONTINUOUS hidden states (never decode the plan), output schema
# (boxes/JSON/prose — the literature's main disagreement) is moot here: the
# prompt's only job is to drive a forward-planning, scene-grounded reasoning
# state. We never feed the final frame (that is the supervision target → leakage).

PLANNING_SYSTEM = (
    "You are an expert visual-reasoning planner. You see the FIRST FRAME of a "
    "video and a task. Reason step by step about how the scene must evolve to "
    "solve it: identify the goal and the constraints (walls, rules, object "
    "identities), the ordered trajectory of motion and interactions, and the "
    "exact final configuration. Keep the scene layout and object identities "
    "consistent throughout."
)
PLANNING_USER = (
    "Task: {prompt}\n"
    "Think through the full solution, then state (1) the ordered sequence of "
    "moves or changes and (2) the final configuration."
)

# Ablation B: ThinkJEPA-style grounded *description* (no forward planning) —
# tests whether forward planning beats plain scene grounding.
DESCRIPTION_SYSTEM = (
    "You are a careful visual analyst. Describe the scene in the image and the task it poses."
)
DESCRIPTION_USER = "Task: {prompt}\nDescribe the scene and what the task requires."

# Ablation C: minimal wrapper — raw task only. Tests how much the scaffolding
# matters versus the bare instruction.
MINIMAL_USER = "{prompt}"


class PromptVariant(str, Enum):
    """Which instruction wrapper to feed the VLM (a core ablation axis)."""

    PLANNING = "planning"  # primary: scene-grounded forward plan
    DESCRIPTION = "description"  # ThinkJEPA-style grounded description
    MINIMAL = "minimal"  # bare task text only


def build_messages(
    prompt_text: str,
    image: Any,
    variant: PromptVariant = PromptVariant.PLANNING,
) -> list[dict[str, Any]]:
    """Build a Qwen-VL chat ``messages`` list for one VBVR clip.

    The returned structure is the standard Qwen-VL multimodal format consumed by
    ``processor.apply_chat_template(messages, ...)``. ``image`` is passed through
    verbatim, so it may be a file path, URL, or ``PIL.Image`` — whatever the
    caller's ``process_vision_info`` step expects.

    Args:
        prompt_text: VBVR ``prompt`` (the task instruction) for this clip.
        image: the first-frame image (path / URL / PIL image).
        variant: which prompt wrapper to use.

    Returns:
        A ``messages`` list with an optional system turn and one user turn that
        carries the image then the (formatted) instruction text.
    """
    if variant is PromptVariant.PLANNING:
        system, user = PLANNING_SYSTEM, PLANNING_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.DESCRIPTION:
        system, user = DESCRIPTION_SYSTEM, DESCRIPTION_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.MINIMAL:
        system, user = None, MINIMAL_USER.format(prompt=prompt_text)
    else:  # pragma: no cover - exhaustive enum
        raise ValueError(f"Unknown prompt variant: {variant}")

    messages: list[dict[str, Any]] = []
    if system is not None:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user},
            ],
        }
    )
    return messages


# --------------------------------------------------------------------------- #
# 2. Tap-layer policy
# --------------------------------------------------------------------------- #
#
# Convention: indices are into the `output_hidden_states` tuple returned by a
# forward pass, which has length `num_hidden_layers + 1`:
#   index 0      = input-embedding output (ThinkJEPA taps this too),
#   index k>=1   = output of decoder layer k,
#   index L      = final layer output  (L == num_hidden_layers).
# The conditioning literature is consistent that the *raw final layer is
# over-specialized* for the next-token objective (LLM2CLIP), so the default
# excludes index L. "third-to-last" == L-2 (LI-DiT / HunyuanVideo skip=2).


class TapPolicy(str, Enum):
    """How to choose which hidden-state layers to cache."""

    MULTI_NO_FINAL = "multi_no_final"  # default: N evenly spaced over [0, L-1]
    MULTI_WITH_FINAL = "multi_with_final"  # N evenly spaced over [0, L] INCL. final L
    THINKJEPA = "thinkjepa"  # N evenly spaced over [0, L-1] incl. ends (their recipe)
    THIRD_TO_LAST = "third_to_last"  # single layer L-2 (LI-DiT / HunyuanVideo)
    FINAL = "final"  # single layer L (ablation lower bound)


def resolve_tap_layers(
    num_hidden_layers: int,
    policy: TapPolicy = TapPolicy.MULTI_NO_FINAL,
    count: int = 8,
) -> list[int]:
    """Resolve a tap policy to concrete hidden-state indices for this model.

    Args:
        num_hidden_layers: the decoder's layer count ``L`` (read from the loaded
            model's config — never hard-coded).
        policy: which selection rule to apply.
        count: number of layers for the multi-layer policies (ignored by the
            single-layer policies).

    Returns:
        Sorted, de-duplicated hidden-state indices in ``[0, L]``.

    Raises:
        ValueError: if ``num_hidden_layers`` or ``count`` is non-positive, or the
            policy is unknown.
    """
    if num_hidden_layers <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {num_hidden_layers}")
    layer = num_hidden_layers

    if policy is TapPolicy.THIRD_TO_LAST:
        return [max(0, layer - 2)]
    if policy is TapPolicy.FINAL:
        return [layer]

    hi = layer - 1  # last index we ever tap (exclude the over-specialized final, L)
    if policy is TapPolicy.THINKJEPA:
        # Reproduce ThinkJEPA's anchor set {0,4,8,12,16,20,24,27} exactly at the
        # depth they used (their max index 27), generalised by the same fractions.
        anchors = (0, 4, 8, 12, 16, 20, 24, 27)
        idx = {round(a / 27 * hi) for a in anchors}
        return sorted(idx)
    if policy is TapPolicy.MULTI_NO_FINAL:
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        if count == 1:
            return [hi]
        idx = {round(i * hi / (count - 1)) for i in range(count)}
        return sorted(idx)
    if policy is TapPolicy.MULTI_WITH_FINAL:
        # Same even spacing but over the FULL range [0, L] so the final layer L is
        # always included (requested for the 100k run: keep the final layer too,
        # alongside the mid-depth taps). count=1 -> just the final layer.
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        if count == 1:
            return [layer]
        idx = {round(i * layer / (count - 1)) for i in range(count)}
        return sorted(idx)
    raise ValueError(f"Unknown tap policy: {policy}")  # pragma: no cover


# --------------------------------------------------------------------------- #
# 3. Token-region tagging + cache schema
# --------------------------------------------------------------------------- #
#
# After re-encoding the full [system | image | instruction | think] sequence we
# tag every position so the connector can pool/resample per region (ThinkJEPA's
# two-stream idea: visual tokens vs reasoning/LM tokens carry complementary
# signal — Table 2 synergy). Stored as an int8 vector alongside the hiddens.


class TokenRegion(int, Enum):
    """Per-token region tag stored in the cache (int8)."""

    OTHER = 0  # system / chat-template scaffolding
    IMAGE = 1  # vision tokens (image placeholder positions)
    INSTRUCTION = 2  # the user task text
    THINK = 3  # the generated reasoning trace


# Which region codes count as "reasoning" hidden states for the reasoning-only
# connector. The extractor tags EVERY generated position (index >= prompt_len) as
# THINK — that is the reasoning trace AND the committed answer tail (see
# extract_vlm_features.py: `regions[prompt_len:] = THINK  # generated reasoning +
# answer tail`, tail-capped to the last max_think_tokens). `answer_text` is an
# extra decoded-string convenience, NOT evidence the answer hiddens are absent:
# they ARE tapped, tagged THINK (code 3, the terminal ~38% of tokens). A
# reasoning-only mask therefore keeps THINK (late reasoning + answer) and drops
# IMAGE(1) + INSTRUCTION(2) (and OTHER(0), which never actually appears here).
REASONING_REGIONS: tuple[TokenRegion, ...] = (TokenRegion.THINK,)


def reasoning_token_mask(
    token_region: "torch.Tensor",
    regions: tuple[TokenRegion, ...] = REASONING_REGIONS,
) -> "torch.Tensor":
    """Boolean keep-mask selecting only the reasoning-region tokens.

    ``True`` = KEEP (a reasoning token), ``False`` = drop. Works on any shape
    (``[T]`` un-batched or ``[B, T]`` batched) since the comparison is elementwise.

    Dependency-light by design: no ``torch`` import — it uses only the passed
    tensor's own operators, so this module stays laptop-importable. The
    ``token_region != token_region`` seed is an all-``False`` bool tensor matching
    the input's shape/device (integer region codes never hold NaN), which also
    makes an empty ``regions`` correctly keep nothing.

    Args:
        token_region: integer :class:`TokenRegion` codes per position.
        regions: region codes to KEEP (default: the reasoning set = THINK).

    Returns:
        A bool tensor, same shape as ``token_region``, ``True`` where the token's
        region is in ``regions``.
    """
    keep = token_region != token_region  # all-False bool, same shape/device
    for r in regions:
        keep = keep | (token_region == int(r))
    return keep


# Qwen3-VL special-token ids (verified from the HF config/tokenizer for the
# Qwen3-VL-Thinking series — 4B and 8B share these ids). The extractor prefers
# reading these from the loaded ``model.config`` / tokenizer; these are fallbacks.
QWEN3VL_IMAGE_TOKEN_ID = 151655
QWEN3VL_VIDEO_TOKEN_ID = 151656
QWEN3VL_VISION_START_ID = 151652
QWEN3VL_VISION_END_ID = 151653
QWEN3VL_THINK_OPEN_ID = 151667
QWEN3VL_THINK_CLOSE_ID = 151668


# Bump when the on-disk layout below changes incompatibly.
# v2: two-stage caches add a `stage_mask` [T] int8 (bit0=prefill view, bit1=postgen
#     view) alongside `hidden`+`token_region`; readers must branch on `two_stage`.
CACHE_SCHEMA_VERSION = 2


def cache_path_for(cache_root: Path, video_rel: str) -> Path:
    """Map a clip's relative video path to its feature-cache path.

    The cache mirrors the video's directory layout with a ``.pt`` suffix, so
    the extractor (which writes) and the connector/dataset (which reads at train
    time, keyed by the ``metadata.csv`` ``video`` column) agree on one rule.

    Args:
        cache_root: root dir the extractor wrote into (``--out``).
        video_rel: video path relative to ``--dataset_base_path`` (the value in
            the DiffSynth ``metadata.csv`` ``video`` column).

    Returns:
        ``<cache_root>/<video_rel without extension>.pt``.
    """
    return cache_root / Path(video_rel).with_suffix(".pt")


@dataclass
class TapConfig:
    """Everything that pins what the extractor caches (and the connector reads).

    Serialised into every cache file so a checkpoint is self-describing and the
    connector can assert it was trained against a matching extraction.

    Attributes:
        model_id: HF id of the frozen VLM (e.g. ``Qwen/Qwen3-VL-8B-Thinking``).
        prompt_variant: which instruction wrapper produced the activations.
        policy: tap-layer selection rule.
        layer_count: ``count`` for the multi-layer policies.
        max_think_tokens: cap on cached reasoning tokens (0 = no cap). Bounds
            storage for the variable-length think trace.
        pool: ``"none"`` keeps per-token states; ``"region_mean"`` stores one
            mean vector per :class:`TokenRegion` per layer (light, lossy).
        dtype: storage dtype for the hidden states (``"bfloat16"`` / ``"float16"``).
        tap_layers: resolved indices, filled in once the model is loaded.
    """

    model_id: str = "Qwen/Qwen3-VL-8B-Thinking"
    prompt_variant: PromptVariant = PromptVariant.PLANNING
    policy: TapPolicy = TapPolicy.MULTI_NO_FINAL
    layer_count: int = 8
    max_think_tokens: int = 256
    pool: str = "none"
    dtype: str = "bfloat16"
    tap_layers: list[int] = field(default_factory=list)

    def resolve(self, num_hidden_layers: int) -> "TapConfig":
        """Fill :attr:`tap_layers` from the loaded model's depth; returns self."""
        self.tap_layers = resolve_tap_layers(num_hidden_layers, self.policy, self.layer_count)
        return self

    def to_dict(self) -> dict[str, Any]:
        """JSON-able summary (enums → their values) for cache metadata/manifests."""
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "model_id": self.model_id,
            "prompt_variant": self.prompt_variant.value,
            "policy": self.policy.value,
            "layer_count": self.layer_count,
            "max_think_tokens": self.max_think_tokens,
            "pool": self.pool,
            "dtype": self.dtype,
            "tap_layers": list(self.tap_layers),
        }
