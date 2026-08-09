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

import re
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

# Ablation D (ENDSTATE): force an EXPLICIT, COMMITTED end-state prediction.
#
# Provenance / grounding (decodability-probe Lever B — the "revised system prompt
# only" lever). The confound-free v2 probe found the free-form PLANNING reasoning
# cache carries NO structure decodable beyond first-frame+prompt. Hypothesis: a
# model FORCED to commit to a concrete end-state (not open-ended "thinking") emits
# more decodable forward structure in its ANSWER span. Sources:
#   * Envision (2512.22626): conditioning a video DiT on an EXPLICIT predicted
#     end-state beats forward-only intent -> put the final-frame description FIRST.
#   * VLWM (2509.02722): goal -> ordered (action, world-state-change) -> final-state
#     CAPTION schema; we mirror it as final-frame -> ordered key steps -> summary.
#   * PromptEOL (2307.16645): a trailing one-sentence summary acts as a compression
#     slot the answer-span probe can tap.
#   * NL, NOT JSON/grammar-constrained: schema constraints degrade reasoning
#     (2408.02442), so we demand plain prose and put descriptive content BEFORE any
#     answer field.
# Like PLANNING, the model NEVER sees the final frame — the "final frame" it
# describes is a PREDICTION from the first frame + task (no leakage). The extra
# structure lives in the committed answer tail (post-gen THINK), which the probe
# isolates as the ``reasoning_answer`` variant.
ENDSTATE_SYSTEM = (
    "You are an expert visual-reasoning planner. You see the FIRST FRAME of a "
    "video and a task; every later frame is hidden. Reason step by step about how "
    "the scene must evolve to complete the task, then COMMIT to a single concrete "
    "prediction of how it ends. Identify the goal, the constraints (walls, rules, "
    "object identities), and the ordered way objects move and interact. Keep the "
    "scene layout and object identities consistent throughout. Do NOT hedge, "
    "list alternatives, or say what 'might' happen — commit to exactly one outcome "
    "and describe it as a definite fact. Write your answer in plain natural-language "
    "prose — never JSON, tables, bullet keys, or bracketed fields."
)
ENDSTATE_USER = (
    "Task: {prompt}\n"
    "Think through the full solution. Then give your answer in exactly this order:\n"
    "First, the FINAL FRAME: describe, in the present tense as if reading off a "
    "photograph of the very last frame, how the scene looks once the task is "
    "complete — every relevant object, where each one ends up, its state, and the "
    "overall spatial configuration.\n"
    "Then, the KEY STEPS: the ordered intermediate states the scene passes through "
    "to reach that final frame, each in one sentence naming what changes.\n"
    "Finally, a SUMMARY: one vivid present-tense sentence that captures the complete "
    "final configuration of the last frame."
)


# Ablation E (VLWM): a structured world-model rollout — goal → ordered
# (action → resulting world-state) → final configuration, as a natural-language
# CAPTION (never JSON).
#
# Provenance / grounding (decodability-probe re-extraction approach #2). ENDSTATE
# commits to the end-state first; VLWM instead makes the model roll the world
# forward one action at a time and, crucially, state the resulting WORLD-STATE
# (positions/configuration of every object) after each action — the schema that
# VLWM shows is the decodable, plannable representation. Sources:
#   * VLWM (2509.02722): a Video World Model predicts, in natural language, a GOAL
#     then an interleaved (action -> resulting world-state) trajectory ending in a
#     final state; the world-state captions are what carries forward-decodable
#     structure. We mirror that schema verbatim as prose.
#   * Envision (2512.22626): an explicit committed end-state helps -> the rollout
#     terminates in a single committed FINAL WORLD-STATE sentence.
#   * PromptEOL (2307.16645): that trailing one-sentence final-state is the
#     compression slot the answer-span `last`/`summary_slot` probe taps.
#   * NL, NOT JSON/grammar-constrained (2408.02442): schema constraints degrade
#     reasoning, so we demand plain prose with the structure carried by wording.
# Like PLANNING/ENDSTATE the model NEVER sees any frame past the first — the rollout
# and final world-state are PREDICTED from the first frame + task (no leakage). The
# committed structure lands in the post-</think> answer, which the probe isolates as
# the ``reasoning_answer`` (answer-span) variant.
VLWM_SYSTEM = (
    "You are a visual world-model planner. You see the FIRST FRAME of a video and a "
    "task; every later frame is hidden. Model the world explicitly: treat the task "
    "as a GOAL, then roll the world forward one action at a time, and after each "
    "action state the resulting world-state — the positions, states, and spatial "
    "configuration of every relevant object at that moment. Keep object identities "
    "and the scene layout consistent as the world evolves, and commit to a single "
    "definite trajectory rather than hedging over alternatives. Write your answer in "
    "plain natural-language prose — never JSON, tables, bullet keys, or bracketed "
    "fields."
)
VLWM_USER = (
    "Task: {prompt}\n"
    "Think through the full solution. Then give your answer in exactly this order:\n"
    "First, the GOAL: one sentence naming the end condition the task requires.\n"
    "Then, the ROLLOUT: an ordered sequence of steps. Write each step as one "
    "sentence of the form 'the <object> <does what>, so now <the resulting "
    "world-state: where everything is and its state>'.\n"
    "Finally, the FINAL WORLD-STATE: one vivid present-tense sentence describing the "
    "complete configuration of the scene in the last frame."
)

# Ablation F (OBSERVED_MOTION): ThinkJEPA-style multi-frame CEILING diagnostic.
#
# *** NOT DEPLOYABLE at generation time. *** Only meaningful when the extractor is
# handed MULTIPLE frames uniformly sampled across the GT video
# (``--num-input-frames N`` > 1) — i.e. it SEES THE FUTURE. ThinkJEPA's frozen VLM
# helps precisely because it observes clip-spanning frames (its real prompt is
# literally "Describe this video."). This variant reproduces that setup to answer the
# ceiling question: IS there decodable final-frame structure AT ALL when the VLM sees
# the motion? If it decodes while single-frame ENDSTATE/VLWM do not, the deficit is
# observed-motion (=> goal-image or a trained predictor); if even it fails, the
# frozen-VLM-hidden-state route is capped. Labelled a ceiling EVERYWHERE it appears.
# It expects a LIST of frames; ``build_messages`` emits one image content per frame.
OBSERVED_MOTION_SYSTEM = (
    "You are a careful visual analyst. You are shown several frames sampled in "
    "temporal order from a single video. Describe what actually happens across them."
)
OBSERVED_MOTION_USER = (
    "Task context: {prompt}\n"
    "The images above are frames sampled in temporal order from ONE video. Describe "
    "what happens across them: the motion of each object and the interactions, and — "
    "in a final present-tense sentence — the exact configuration of the LAST frame."
)


# Ablation G (DELTA): deployable single-frame prompt that asks explicitly for the
# CHANGE (first->final), not the absolute end-state.
#
# Provenance / grounding (decodability-probe methodology fix, 2026-07-28). The probe
# audit found every prior deployable variant (PLANNING/ENDSTATE/VLWM) pointed its
# compression slot at the ABSOLUTE final configuration, which is ~93% redundant with
# the first frame (final-frame DINOv2-CLS predictable from first+prompt at cos 0.936).
# The target was later reframed to the DELTA (final-first) but the SOURCE prompt was
# never reframed — a source<->target mismatch. This variant closes that cell: the model
# is asked to commit to what is DIFFERENT, so the answer-span compression slot holds the
# delta. Sources:
#   * DiffCap-Bench (2605.04503): the winning image-difference protocol is "describe the
#     observable changes required to transform image 1 into image 2" (transform framing),
#     NOT "describe the final image"; Thinking variants beat Instruct on it.
#   * CLEVR-Change (1901.02527): the canonical delta taxonomy — appear / disappear /
#     move (from->to) / attribute-change — plus an explicit UNCHANGED slot.
#   * MuirBench (2406.09411) / difference-hallucination: VLMs invent changes when none
#     exist; an explicit "unchanged" clause + an evidence guard ("only assert changes you
#     can justify") suppress the dominant false-positive failure mode.
#   * IDP<->FDP asymmetry (2506.06006): predicting a future difference from ONE frame is
#     the hard (FDP) direction — this variant is the deployable, harder cell; DIFF_CEILING
#     below is the easy (IDP) ceiling that sees both frames.
# Like PLANNING/ENDSTATE/VLWM the model NEVER sees any frame past the first — the delta it
# describes is PREDICTED from the first frame + task (no leakage). The committed delta lands
# in the post-</think> answer, isolated by the probe as the ``reasoning_answer`` variant.
DELTA_SYSTEM = (
    "You are an expert visual-reasoning planner. You see the FIRST FRAME of a video "
    "and a task; every later frame is hidden. Reason step by step about how the scene "
    "must evolve to complete the task, then COMMIT to what will be DIFFERENT between "
    "this first frame and the final frame once the task is complete. For each object "
    "that changes, state where it starts and where it ends, and whether it appears, "
    "disappears, moves, or changes state. Do NOT re-describe anything that stays the "
    "same, and only assert a change you can justify from the first frame and the task. "
    "Do NOT hedge or list alternatives — commit to exactly one outcome. Write your "
    "answer in plain natural-language prose — never JSON, tables, bullet keys, or "
    "bracketed fields."
)
DELTA_USER = (
    "Task: {prompt}\n"
    "Think through the full solution. Then give your answer in exactly this order:\n"
    "First, the CHANGES: for every object that will move or change, one sentence of the "
    "form 'the <object> moves from <start position> to <end position>' or 'the <object> "
    "appears / disappears / changes to <new state>'. Name only what actually changes.\n"
    "Then, UNCHANGED: one sentence naming what stays the same between the first and final "
    "frame.\n"
    "Finally, a SUMMARY: one vivid present-tense sentence describing ONLY the net "
    "difference between the first frame and the final frame."
)


# Ablation H (DIFF_CEILING): image-difference-captioning CEILING.
#
# *** NOT DEPLOYABLE at generation time. *** Requires TWO frames — the FIRST and the
# FINAL — so it SEES THE FUTURE. Use with ``--num-input-frames 2`` (uniform sampling of
# 2 frames spanning the GT clip = [first, final]). This is the clean IDP (inverse) ceiling
# for the DELTA target: given both frames, describe the difference — the task 2506.06006
# shows VLMs CAN do, unlike single-frame future prediction. If an image-token/answer
# readout decodes the delta here but NOT from single-frame DELTA, the deficit is
# observation (=> goal-image / trained predictor); if even this fails to beat the
# first-frame baseline, the frozen-VLM readout (or the Qwen->DINOv2 cross-space) is the
# wall. Sources: DiffCap-Bench (2605.04503) transform-framing protocol verbatim;
# CLEVR-Change (1901.02527) taxonomy; MuirBench (2406.09411) hallucination guard. It
# expects a LIST of exactly two frames; ``build_messages`` emits one image content per
# frame in order (image 1 = first, image 2 = final).
DIFF_CEILING_SYSTEM = (
    "You are a careful visual analyst. You are shown TWO frames from one video: image 1 "
    "is the FIRST frame and image 2 is the FINAL frame. Describe the observable changes "
    "required to transform image 1 into image 2. Ground every change in what is visibly "
    "different between the two images; if something is unchanged, do not mention it, and "
    "do not invent changes that are not visible."
)
DIFF_CEILING_USER = (
    "Task context: {prompt}\n"
    "Image 1 is the FIRST frame and image 2 is the FINAL frame of the same video. "
    "Describe the observable changes required to transform image 1 into image 2: for each "
    "object, whether it appears, disappears, moves (from where to where), or changes its "
    "state or attributes. End with one present-tense sentence that summarizes the overall "
    "difference between the first and final frame."
)


# Ablation I (ENDSTATE_ORACLE): the ORACLE-PLAN CEILING for the text-conditioning arm.
#
# *** NOT DEPLOYABLE at generation time. *** Requires TWO frames — the FIRST and the
# FINAL — so it SEES THE FUTURE. Use with ``--num-input-frames 2`` ([first, final]).
#
# Why this exists and why it is NOT ``DIFF_CEILING``. The oracle arm asks one question:
# *if the plan were perfect, does the WAN DiT score any better?* For that answer to mean
# anything, the oracle text must differ from the deployed ENDSTATE text in **content
# correctness ONLY** — never in schema, section labels, or framing. ``DIFF_CEILING`` fails
# all three: it emits unlabelled delta prose, so ``build_plan_metadata.section()`` (which
# extracts the literal labels "final frame" / "key steps" / "summary") returns EMPTY for
# every section and the composed prompt would silently carry no plan at all; and its delta
# framing ("the ball moves from A to B") is a different content type from ENDSTATE's
# absolute end-state ("the ball rests at B"). A negative result under DIFF_CEILING could
# not distinguish "a perfect plan does not help" from "we changed the schema".
#
# So this variant is ENDSTATE **verbatim** with exactly two edits: the system turn says the
# final frame is SHOWN as image 2 (not hidden), and the user turn's preamble names the two
# images instead of asking the model to think the solution through. The three output-section
# instructions (FINAL FRAME / KEY STEPS / SUMMARY) are byte-identical to ENDSTATE, so the
# whole downstream pipeline — ``section()``, ``final_state_caption()``, the SUMMARY-first
# 512-token composition — is unchanged.
#
# Honest limitation: with two frames the KEY STEPS are still INFERRED, not observed, so this
# is an END-STATE oracle, not a trajectory oracle. That matters little because STEPS are the
# first clause trimmed by Wan's 512-token umT5 cap; feeding strided frames would make them
# observed at extra decode cost.
#
# Generation config should stay identical to the deployed run (thinking_budget 512, same
# sampling): parity matters more than squeezing the oracle, and the model is reading an
# answer off image 2 rather than deriving one.
ENDSTATE_ORACLE_SYSTEM = (
    "You are an expert visual-reasoning analyst. You are shown TWO frames of a video: "
    "image 1 is the FIRST frame and image 2 is the ACTUAL FINAL frame. Describe how the "
    "scene evolves from the first frame to the final frame to complete the task. Identify "
    "the goal, the constraints (walls, rules, object identities), and the ordered way "
    "objects move and interact. Read the outcome off image 2 — do not guess it, and do not "
    "assert anything image 2 does not show. Keep the scene layout and object identities "
    "consistent throughout. Do NOT hedge, list alternatives, or say what 'might' happen — "
    "state exactly one outcome as a definite fact. Write your answer in plain "
    "natural-language prose — never JSON, tables, bullet keys, or bracketed fields."
)
ENDSTATE_ORACLE_USER = (
    "Task: {prompt}\n"
    "Image 1 is the FIRST frame and image 2 is the ACTUAL FINAL frame of the same video. "
    "Give your answer in exactly this order:\n"
    # --- the three clauses below are byte-identical to ENDSTATE_USER ---
    "First, the FINAL FRAME: describe, in the present tense as if reading off a "
    "photograph of the very last frame, how the scene looks once the task is "
    "complete — every relevant object, where each one ends up, its state, and the "
    "overall spatial configuration.\n"
    "Then, the KEY STEPS: the ordered intermediate states the scene passes through "
    "to reach that final frame, each in one sentence naming what changes.\n"
    "Finally, a SUMMARY: one vivid present-tense sentence that captures the complete "
    "final configuration of the last frame."
)


class PromptVariant(str, Enum):
    """Which instruction wrapper to feed the VLM (a core ablation axis)."""

    PLANNING = "planning"  # primary: scene-grounded forward plan
    DESCRIPTION = "description"  # ThinkJEPA-style grounded description
    MINIMAL = "minimal"  # bare task text only
    ENDSTATE = "endstate"  # explicit committed end-state (probe: final-frame-first)
    VLWM = "vlwm"  # structured world-model rollout: goal->action/state->final
    OBSERVED_MOTION = "observed_motion"  # multi-frame CEILING (sees future; NOT deployable)
    DELTA = "delta"  # deployable 1-frame: predict the CHANGE first->final (not end-state)
    DIFF_CEILING = "diff_ceiling"  # 2-frame image-difference CEILING (sees final; NOT deployable)
    # 2-frame ORACLE-PLAN ceiling: ENDSTATE schema verbatim, but the final frame is SHOWN.
    # The oracle arm's generator (sees final; NOT deployable).
    ENDSTATE_ORACLE = "endstate_oracle"


def build_messages(
    prompt_text: str,
    image: Any,
    variant: PromptVariant = PromptVariant.PLANNING,
) -> list[dict[str, Any]]:
    """Build a Qwen-VL chat ``messages`` list for one VBVR clip.

    The returned structure is the standard Qwen-VL multimodal format consumed by
    ``processor.apply_chat_template(messages, ...)``. ``image`` is passed through
    verbatim, so it may be a file path, URL, or ``PIL.Image`` — whatever the
    caller's ``process_vision_info`` step expects. It may ALSO be a *list* of such
    images (the OBSERVED_MOTION multi-frame ceiling): each element becomes its own
    ``{"type": "image"}`` content entry, in order, before the instruction text.

    Args:
        prompt_text: VBVR ``prompt`` (the task instruction) for this clip.
        image: the first-frame image (path / URL / PIL image), OR a list of frames
            (multi-frame variants). A single image and ``[image]`` are equivalent.
        variant: which prompt wrapper to use.

    Returns:
        A ``messages`` list with an optional system turn and one user turn that
        carries the image(s) then the (formatted) instruction text.
    """
    if variant is PromptVariant.PLANNING:
        system, user = PLANNING_SYSTEM, PLANNING_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.DESCRIPTION:
        system, user = DESCRIPTION_SYSTEM, DESCRIPTION_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.MINIMAL:
        system, user = None, MINIMAL_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.ENDSTATE:
        system, user = ENDSTATE_SYSTEM, ENDSTATE_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.VLWM:
        system, user = VLWM_SYSTEM, VLWM_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.OBSERVED_MOTION:
        system, user = OBSERVED_MOTION_SYSTEM, OBSERVED_MOTION_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.DELTA:
        system, user = DELTA_SYSTEM, DELTA_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.DIFF_CEILING:
        system, user = DIFF_CEILING_SYSTEM, DIFF_CEILING_USER.format(prompt=prompt_text)
    elif variant is PromptVariant.ENDSTATE_ORACLE:
        system, user = ENDSTATE_ORACLE_SYSTEM, ENDSTATE_ORACLE_USER.format(prompt=prompt_text)
    else:  # pragma: no cover - exhaustive enum
        raise ValueError(f"Unknown prompt variant: {variant}")

    # Accept one image or an ordered list of frames -> one image content per frame.
    frames = image if isinstance(image, (list, tuple)) else [image]
    content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in frames]
    content.append({"type": "text", "text": user})

    messages: list[dict[str, Any]] = []
    if system is not None:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
    messages.append({"role": "user", "content": content})
    return messages


# --------------------------------------------------------------------------- #
# 1b. Parsing a generated answer back out of the raw completion
# --------------------------------------------------------------------------- #
# These two helpers were validated by the answer-text solve-rate test (2026-07-29):
# the ENDSTATE *summary* slot they extract scored final-frame retrieval at 168x chance
# (top-1 0.336 vs chance 0.002) and 0.746 on a both-frames VLM judge, on 500 bench clips.
# They live here (with the prompts that produce the text) so generation, probing and
# conditioning all parse the completion identically.

_THINK_CLOSE = "</think>"


def answer_after_think(text: str) -> str:
    """Return the committed answer: everything after the LAST ``</think>``.

    A Thinking model emits ``<think>...</think>`` then its committed answer. When the
    trace never closed (generation hit the token cap mid-reasoning) there is no answer
    span, and the whole completion is returned so the caller still gets usable text.

    Args:
        text: The raw completion from the model.

    Returns:
        The stripped post-``</think>`` span, or the stripped whole text if it never closed.
    """
    i = text.rfind(_THINK_CLOSE)
    return (text[i + len(_THINK_CLOSE) :] if i >= 0 else text).strip()


def final_state_caption(answer: str, variant: PromptVariant = PromptVariant.ENDSTATE) -> str:
    """Extract the most final-state-descriptive slice of an answer, for a text encoder.

    ENDSTATE/VLWM/DELTA answers are ordered so that a single compressed present-tense
    sentence lands last (``SUMMARY``/``FINAL WORLD-STATE``), which is the slot a
    64-token text encoder can consume whole. Falls back to the leading descriptive
    section, then to the entire answer.

    Args:
        answer: The committed answer (see :func:`answer_after_think`).
        variant: Which prompt produced it; DESCRIPTION/MINIMAL are already short
            captions and are returned unchanged.

    Returns:
        The caption slice (stripped). Never empty unless ``answer`` is empty.
    """
    if variant in (PromptVariant.DESCRIPTION, PromptVariant.MINIMAL):
        return answer.strip()
    for pattern in (
        r"(?:summary|final world-state)\s*[:\-]?\s*(.+)",
        r"final frame\s*[:\-]?\s*(.+?)(?:key steps|$)",
        r"(?:changes)\s*[:\-]?\s*(.+?)(?:unchanged|$)",
    ):
        m = re.search(pattern, answer, flags=re.IGNORECASE | re.DOTALL)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return answer.strip()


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
