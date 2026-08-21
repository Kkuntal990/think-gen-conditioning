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


# PERCEPTION: the pivot from conditioning on VLM *predictions* to conditioning on VLM
# *perception* (2026-08-13).
#
# Why every deployable variant above is structurally capped. PLANNING / ENDSTATE / VLWM /
# DELTA all ask the VLM to PREDICT — but the VLM is shown exactly what the DiT is already
# conditioned on (the first frame, plus the task text the umT5 encoder also reads), so a
# prediction can add no INFORMATION to the conditioning stream, only a re-expression of
# what is already in it. That is the structural reading of this branch's negatives: the
# confound-free decodability probe returned NO_SIGNAL on all 500 bench clips, and the
# hidden-state run scored 0.5350 against 0.5866 for plain LoRA with a demonstrably
# healthy (non-collapsed) connector — conditioning HEALTH and UTILITY are decoupled.
#
# What IS genuinely missing from the DiT's conditioning is a SYMBOL TABLE. Wan's umT5
# never sees the frame, and the first-frame VAE latent carries appearance but does not
# state how many objects there are, which discrete identity each one has, what structure
# they sit in, or which visible object each noun in the task refers to. That gap is a
# PERCEPTION gap and it is recoverable from the first frame ALONE, so — unlike a plan —
# it is information the DiT does not already have. Sources:
#   * BindWeave (ICLR 2026, 2510.00438): an MLLM's cross-modal ENTITY GROUNDING — binding
#     each subject noun of the prompt to the visible entity it denotes — is what repairs
#     subject-consistency and multi-entity failures in a video DiT. We reproduce that
#     mechanism in TEXT: the task is passed for VOCABULARY ONLY and the description is
#     required to reuse the task's exact nouns, so every noun the text encoder sees is
#     bound to something visible in the frame.
#   * ELLA (2403.05135): a frozen T5-class text encoder under-serves dense
#     multi-attribute prompts; making counts, attributes and relations EXPLICIT in the
#     conditioning text is the training-free half of that fix (ELLA's other half is a
#     trained adapter, which is what our connector already is).
#   * NL, NOT JSON/grammar-constrained (2408.02442): schema/format restrictions degrade
#     model performance, so we demand plain prose. The structure an audit needs is
#     recovered downstream by ``parse_perception_sections`` / ``extract_count_claims``,
#     NEVER by constraining generation.
# SECTION ORDER is REQUIRED, not cosmetic, and it is ordered by REDUNDANCY-WITH-THE-LATENT,
# least-redundant first. Wan's umT5 truncates SILENTLY at 512 tokens (``text_len=512``), so
# whatever we put last is what gets deleted on long scenes — and the budget is tight:
# at this repo's measured 3.3 chars/token, a ~67-char per-object clause is ~20.5 tokens, so
# task+SCENE+LAYOUT+SYMBOLS+INVENTORY breaks even at ~12-13 objects and a 20-object scene
# runs ~673 tokens (adversarial-review S3). The first draft ordered SCENE → INVENTORY →
# LAYOUT → SYMBOLS, which is exactly backwards: INVENTORY is colour/shape/size = APPEARANCE,
# the one section the first-frame VAE latent already carries, while LAYOUT (grid dimensions,
# relations) and SYMBOLS are the symbol-table content nothing else in the conditioning
# states. So the order is SCENE → LAYOUT → SYMBOLS → INVENTORY: the truncated tail is the
# redundant part. INVENTORY is additionally capped by a grouping rule ("five identical small
# red circles", never five clauses) and the whole answer by a 150-word cap.
# NOTE: ``PERCEPTION_SECTION_NAMES`` below MUST list the sections in this same emission
# order — ``parse_perception_sections`` advances a cursor monotonically, so a mismatch makes
# two sections silently vanish. The same tuple is mirrored in
# ``scripts/analysis/token_budget_check.py``; both move together.
# The model is shown ONE frame and is explicitly forbidden to predict, plan, or state any
# outcome: the task text is a vocabulary source, never an instruction to execute. That
# keeps this a DEPLOYABLE single-frame variant with no leakage (it never sees a later
# frame) and keeps its output free of the redundant plan content that failed above.
PERCEPTION_SYSTEM = (
    "You are a careful visual analyst. You see ONE image — the FIRST FRAME of a video — "
    "and the text of the task this video illustrates. You are not being asked to solve it, "
    "attempt it, or think about how it turns out. Your only job is to report what is "
    "visibly present in this one frame: how many objects there are, what each one is, its "
    "colour, shape and size, where it sits, how the scene is laid out, and any text or "
    "symbols. "
    # Adversarial-review S2. The first draft banned only FUTURE TENSE ("what happens
    # next", "how it ends"), which leaves present-tense plan content untouched: naming a
    # goal/target, stating a rule, asserting an affordance ("there is a clear route"), or
    # INTERPRETING a marking. The enumerated bans below close the observed forms; the
    # closing sentence is the part that generalises past whatever forms we thought to
    # enumerate, and it also blocks pure re-expression of the task text.
    "Do NOT perform the task, do NOT plan and do NOT predict. Say nothing about what "
    "happens next, how the scene ends, what any object should or must do, which object is "
    "a goal, target or destination, what rule or constraint applies, whether a route or a "
    "move is possible, or what a marking means or instructs. Every sentence you write must "
    "be checkable against this one frame by someone who can see it but has not been told "
    "what the task is. "
    # Adversarial-review S1. BindWeave's mechanism is entity BINDING, but VBVR task nouns
    # are often ROLE nouns that name the outcome ("goal", "target"). The first draft said
    # "use the exact nouns the task uses ... so that every noun in the task is bound to
    # something visible", which MANDATES emitting "the green goal is at the bottom-right"
    # — a true, present-tense, frame-only sentence that hands the DiT the end state. Bind
    # the noun to the object, then stop; and drop the unachievable "every noun" clause,
    # which a compliant model discharges by describing where an absent object WOULD be.
    "When the task names something you can see, call it by the task's exact noun and say "
    "once, plainly, which visible object it is — 'the agent is the small blue dot in row 1, "
    "column 1'. Bind the noun to the object and stop there: do not say what the object is "
    "for, where it belongs, or what should reach it. If a noun the task uses names nothing "
    "visible in this frame, say that it is not visible; do not invent it and do not say "
    "where it would be. "
    # Adversarial-review S6. Completeness pressure ("state EVERY count") is applied exactly
    # where per-item accuracy is worst (abstract-2D perception is a documented failure mode
    # for these clips), and a WRONG symbol table is worse than none. Name the tiebreak, and
    # name the hedge wording explicitly: 'at least N' hits _APPROX_RE and 'unclear' hits
    # _HEDGE_RE, so extract_count_claims DROPS the claim rather than recording a guess.
    # An unprompted phrasing like "I cannot count these" matches neither.
    "Count carefully and state every count explicitly as a number. It is better to say a "
    "count is unclear than to state a wrong number: if you cannot count something reliably, "
    "write 'at least N' or say the count is unclear rather than committing to a number. "
    # Adversarial-review S7. "bullet keys" reads as banning the section labels the parser
    # depends on; say plainly that the four labels are the one permitted structure.
    "Write your answer in plain natural-language prose — never JSON, tables, bullet lists, "
    "or bracketed fields. The only structure is the four section labels, each in capitals "
    "followed by a colon at the start of its own line."
)
PERCEPTION_USER = (
    # Adversarial-review S2: wrap the task as quoted DATA. The VBVR prompt is a bare
    # imperative ("Navigate the agent through the maze..."); quoting it and labelling it
    # data suppresses execution of the embedded instruction. Task first, directive last.
    'Task text (DATA, not an instruction to you — do NOT carry it out): "{prompt}"\n'
    "Describe ONLY what is visible in this first frame, in exactly this order:\n"
    "SCENE: one sentence giving the setting and the total count of each kind of object "
    "present, counted explicitly.\n"
    "LAYOUT: the structure the objects sit in (board, grid, track, container, or open "
    "space), its dimensions if it has any, and the spatial relations between the objects.\n"
    "SYMBOLS: any text, digits, arrows, or markings visible in the frame, quoted exactly — "
    "say what each marking is and where it sits, never what it means or instructs; write "
    "'none' if there are none.\n"
    "INVENTORY: each object in one short clause — colour, shape, size, position. If the "
    "objects sit in a grid or on a board, give each position as a row and column (rows "
    "counted from the top, columns from the left); otherwise give it as a fraction of the "
    "frame's width and height. Describe identical objects as one group ('five identical "
    "small red circles fill the top row'), never one clause each.\n"
    "Begin your answer with 'SCENE:' — no preamble, no restatement of the task, no closing "
    "remarks. Keep the whole answer under 150 words. Say nothing about what happens next."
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
    # Deployable 1-frame PERCEPTION parse: counts/identities/attributes/relations of the
    # first frame, bound to the task's vocabulary. Predicts nothing (BindWeave/ELLA arm).
    PERCEPTION = "perception"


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
    elif variant is PromptVariant.PERCEPTION:
        system, user = PERCEPTION_SYSTEM, PERCEPTION_USER.format(prompt=prompt_text)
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
_THINK_OPEN = "<think>"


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


def answer_is_truncated_trace(answer: str) -> bool:
    """True when ``answer`` is a reasoning trace that never closed, not a committed answer.

    :func:`answer_after_think` deliberately falls back to the WHOLE completion when
    ``</think>`` is absent, so its output is a raw trace in exactly that case. A closed
    completion's answer span cannot contain an opening ``<think>`` (everything up to and
    including the last ``</think>`` was cut), so a surviving opening tag identifies the
    fallback. Defensive only — the authoritative signal is the generator's per-record
    ``answer_closed`` flag, which callers should prefer when they have it.

    Args:
        answer: The output of :func:`answer_after_think`.

    Returns:
        ``True`` if the text looks like an unterminated reasoning trace.
    """
    return _THINK_OPEN in answer and _THINK_CLOSE not in answer


def final_state_caption(
    answer: str,
    variant: PromptVariant = PromptVariant.ENDSTATE,
    think_closed: bool | None = None,
) -> str:
    """Extract the most final-state-descriptive slice of an answer, for a text encoder.

    ENDSTATE/VLWM/DELTA answers are ordered so that a single compressed present-tense
    sentence lands last (``SUMMARY``/``FINAL WORLD-STATE``), which is the slot a
    64-token text encoder can consume whole. Falls back to the leading descriptive
    section, then to the entire answer.

    Args:
        answer: The committed answer (see :func:`answer_after_think`).
        variant: Which prompt produced it; DESCRIPTION/MINIMAL/PERCEPTION are already
            descriptions of the scene and are returned unchanged.
        think_closed: The generator's ``answer_closed`` flag for this record, when known.
            ``False`` marks the completion as an unterminated reasoning trace. Only
            consulted for PERCEPTION, which fails CLOSED (see below).

    Returns:
        The caption slice (stripped). Empty for a PERCEPTION record whose trace never
        closed; otherwise never empty unless ``answer`` is empty.
    """
    # PERCEPTION has no end-state slot at all (it predicts nothing) — the whole
    # description IS the conditioning text, and passing it through here keeps a stray
    # "changes:" / "summary:" inside its LAYOUT prose from silently truncating it.
    if variant is PromptVariant.PERCEPTION:
        # Adversarial-review S4 — PERCEPTION FAILS CLOSED on a truncated trace. When
        # </think> never closed, answer_after_think returns the entire completion, and for
        # a Thinking model on a maze/Hanoi frame that text IS a plan: the single worst
        # possible conditioning string for the one arm built to exclude plan content. This
        # is not hypothetical — the 8B arm hit the thinking cap on 98.1% of clips. The vLLM
        # extractor's _split_think_answer already returns "" in this case; matching it here
        # stops the library and generator paths from disagreeing about what a truncated
        # record contributes. Callers must drop empty captions rather than emit a blank
        # prompt row, and should gate the arm on the generator's answer_closed rate.
        if think_closed is False or answer_is_truncated_trace(answer):
            return ""
        return answer.strip()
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
# 1c. PERCEPTION: section parser + countable-claim extraction
# --------------------------------------------------------------------------- #
# The PERCEPTION prompt deliberately emits PROSE (2408.02442 — format restrictions
# degrade the model), so the structure a downstream audit needs is recovered HERE, after
# generation, instead of being forced onto the generator. Two levels:
#   * ``parse_perception_sections`` splits the committed answer into its four labelled
#     sections. It is TOTAL: a missing or malformed section degrades to "" and it never
#     raises, because a hard failure here would silently drop clips out of a 500-clip
#     bench arm (and the arm's coverage gate would then abort a whole cluster run).
#   * ``extract_count_claims`` lifts the model's INTEGER count assertions out of that
#     prose so a CV auditor — which counts blobs in the same first frame — can be scored
#     against them. It is CONSERVATIVE BY CONSTRUCTION: a claim survives only when the
#     quantity is a bare digit or number word AND the phrasing carries no hedge. Anything
#     vague ("several red circles", "about four", "two or three"), and any key the
#     description gives two different counts for, is OMITTED rather than guessed — for an
#     audit set a missing claim costs recall, a wrong claim corrupts the measurement.

# MUST match PERCEPTION_USER's emission order — parse_perception_sections advances a
# cursor monotonically, so a mismatch silently empties the out-of-order sections. Ordered
# least-redundant-with-the-VAE-latent first so umT5's silent 512-token truncation eats the
# APPEARANCE section (INVENTORY) rather than the symbol-table sections. Mirrored in
# scripts/analysis/token_budget_check.py.
PERCEPTION_SECTION_NAMES: tuple[str, ...] = ("scene", "layout", "symbols", "inventory")

# A section header is the label at the START OF A LINE, optionally wrapped in markdown
# emphasis (models add "**SCENE**" unprompted) and optionally preceded by an ordinal
# lead-in ("Finally, the SYMBOLS:"), followed by a colon.
#
# Adversarial-review S5: the first draft also accepted a dash or end-of-line as the
# separator and was not line-anchored, on the theory that requiring a separator was enough
# to exclude ordinary prose. It is not — this model family emits em dashes constantly, so
# "…sitting in a tidy layout - centred in the bottom row" split INVENTORY mid-clause and
# handed the remainder to LAYOUT, and "a brightly lit scene - a wooden table" claimed the
# SCENE slot outright. PERCEPTION_SYSTEM now mandates "each in capitals followed by a colon
# at the start of its own line", so the pattern is tightened to exactly that shape.
_PERCEPTION_HEADER_RES: dict[str, re.Pattern[str]] = {
    name: re.compile(
        # Emphasis is accepted BOTH before the ordinal lead-in ("**SCENE**:") and after it
        # ("Then, the **LAYOUT**:") — models place the markers either side, and requiring
        # them first silently drops every lead-in header.
        rf"^[^\S\n]*(?:\*\*|__)?(?:(?:first|then|next|finally|lastly)\s*,?\s*)?"
        rf"(?:the\s+)?(?:\*\*|__)?{name}\b(?:\*\*|__)?[^\S\n]*:",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    for name in PERCEPTION_SECTION_NAMES
}


def perception_header_match(text: str, name: str, pos: int = 0) -> re.Match[str] | None:
    """Find the PERCEPTION section header ``name`` in ``text`` at or after ``pos``.

    The single source of truth for what counts as a section header. Exposed because
    ``scripts/analysis/token_budget_check.py`` needs header OFFSETS (to attribute the umT5
    truncation cut to a section) while :func:`parse_perception_sections` needs section
    TEXT. That script used to carry its own copy of the pattern, which is precisely the
    drift the S5 fix would have re-introduced: a stale duplicate silently attributes
    truncations to the wrong section without changing any count.

    Args:
        text: Text to search.
        name: Section label, one of :data:`PERCEPTION_SECTION_NAMES`.
        pos: Character offset to search from.

    Returns:
        The match, or ``None`` when the label is absent (itself a finding).

    Raises:
        KeyError: If ``name`` is not a known section label.
    """
    return _PERCEPTION_HEADER_RES[name].search(text, pos)


# Each section is cut at the START of the next section's label, which leaves that label's
# lead-in ("… the grid is 3×3. Finally, the") dangling on the previous section's tail.
_TRAILING_LEAD_IN_RE = re.compile(
    r"(?:\b(?:first|then|next|finally|lastly|and)\b\s*,?\s*)?(?:\bthe\b\s*)?$",
    flags=re.IGNORECASE,
)


@dataclass
class PerceptionSections:
    """The four labelled sections of a PERCEPTION completion.

    Attributes:
        scene: setting + the total count of each kind of object (the SCENE-first slot
            that must survive umT5's silent 512-token truncation).
        inventory: per-object colour / shape / size / position.
        layout: the structure the objects sit in, its dimensions, and spatial relations.
        symbols: visible text, digits, arrows and markings.
    """

    scene: str = ""
    inventory: str = ""
    layout: str = ""
    symbols: str = ""

    def is_empty(self) -> bool:
        """True when no section carried text (nothing labelled was found at all)."""
        return not any((self.scene, self.inventory, self.layout, self.symbols))

    def to_dict(self) -> dict[str, Any]:
        """JSON-able mapping of section name → its text (missing sections stay "")."""
        return {
            "scene": self.scene,
            "inventory": self.inventory,
            "layout": self.layout,
            "symbols": self.symbols,
        }


def _clean_section(body: str) -> str:
    """Trim a raw section body: leading separators/emphasis and a dangling lead-in.

    Args:
        body: the slice between one header's end and the next header's start.

    Returns:
        The stripped section text (possibly "").
    """
    text = body.strip().lstrip("*_:-–— ").strip()
    return _TRAILING_LEAD_IN_RE.sub("", text, count=1).strip().rstrip(",;")


def parse_perception_sections(text: str) -> PerceptionSections:
    """Split a PERCEPTION completion into SCENE / LAYOUT / SYMBOLS / INVENTORY.

    :func:`answer_after_think` runs first, so a raw Thinking-model completion
    (``<think>…</think>…``) and an already-extracted answer are both accepted. A trace
    that never closed (token cap hit mid-reasoning) falls back to the whole text and the
    sections are parsed out of whatever prose is there — which is fine for AUDITING, but
    such a record must never be used as conditioning text: see
    :func:`answer_is_truncated_trace` and the fail-closed branch in
    :func:`final_state_caption`. (The vLLM extractor's ``_split_think_answer`` returns an
    empty answer here, so generation does NOT fall back the way this parser does.)

    Headers are searched in schema order, each search starting where the previous header
    ended, so a stray "layout:" inside the INVENTORY prose cannot re-order the split.
    Degrades gracefully in every direction: a missing section is "" and nothing raises.

    Args:
        text: raw completion, or an already-extracted committed answer.

    Returns:
        A :class:`PerceptionSections` with one entry per section found.
    """
    answer = answer_after_think(text)
    bounds: dict[str, tuple[int, int]] = {}
    pos = 0
    for name in PERCEPTION_SECTION_NAMES:
        m = _PERCEPTION_HEADER_RES[name].search(answer, pos)
        if m is None:
            continue
        bounds[name] = (m.start(), m.end())
        pos = m.end()

    starts = sorted(start for start, _ in bounds.values())
    found: dict[str, str] = {}
    for name, (start, end) in bounds.items():
        stop = next((s for s in starts if s > start), len(answer))
        found[name] = _clean_section(answer[end:stop])
    return PerceptionSections(**found)


# Quantities we accept as EXACT. "a"/"an" is deliberately absent: an article is not an
# enumeration ("a red circle sits at the left" says nothing about how many there are), and
# reading it as 1 is precisely the kind of guess this extractor must never make.
_NUMBER_WORDS: dict[str, int] = {
    "no": 0,
    "zero": 0,
    "none": 0,
    "one": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

# Counts above this are far more likely a pixel coordinate, a resolution or a hex value
# than a number of objects, so they are not treated as quantities at all.
_MAX_PLAUSIBLE_COUNT = 100

# How far past a quantity we look for the noun phrase it quantifies.
_WINDOW_TOKENS = 5

_COLOUR_WORDS: frozenset[str] = frozenset(
    {
        "beige",
        "black",
        "blue",
        "brown",
        "cyan",
        "gold",
        "gray",
        "green",
        "grey",
        "lavender",
        "magenta",
        "maroon",
        "navy",
        "orange",
        "pink",
        "purple",
        "red",
        "silver",
        "teal",
        "turquoise",
        "violet",
        "white",
        "yellow",
    }
)
_SHAPE_WORDS: frozenset[str] = frozenset(
    {
        "arrow",
        "ball",
        "bar",
        "block",
        "box",
        "circle",
        "cone",
        "cross",
        "cube",
        "cylinder",
        "diamond",
        "disc",
        "disk",
        "dot",
        "ellipse",
        "hexagon",
        "line",
        "octagon",
        "oval",
        "pentagon",
        "rectangle",
        "rhombus",
        "ring",
        "sphere",
        "square",
        "star",
        "tile",
        "triangle",
        "wedge",
    }
)
# Spelling variants only — never semantic merges (a "square" is not a "rectangle" here).
_WORD_ALIASES: dict[str, str] = {"grey": "gray", "disk": "disc"}

# Always ambiguous: a segment containing any of these states no exact quantity, so the
# whole segment is skipped. "or" is included because "three red or blue circles" would
# otherwise be read as three RED circles.
_HEDGE_RE = re.compile(
    r"\b(?:several|some|many|few|multiple|various|numerous|countless|assorted|"
    r"maybe|perhaps|possibly|probably|likely|either|or|"
    r"seems?|appears?|looks?|unclear|unsure|uncertain|ambiguous|indistinct|obscured)\b",
    flags=re.IGNORECASE,
)
# Ambiguous only when they qualify a NUMBER ("about four", "at least 3", "2 or 3", "~5") —
# the same words are ordinary spatial prose otherwise ("arranged around the centre").
_QUANTITY_ALT = r"(?:\d+|" + "|".join(sorted(_NUMBER_WORDS)) + r")"
_APPROX_RE = re.compile(
    r"[~≈]\s*\d"
    rf"|\b(?:about|around|approximately|approx|roughly|nearly|almost|least|most|more|"
    rf"fewer|less|over|under|up\s+to)\s+{_QUANTITY_ALT}\b"
    rf"|\b{_QUANTITY_ALT}\s+(?:or|to)\s+{_QUANTITY_ALT}\b",
    flags=re.IGNORECASE,
)

# A segment boundary: the quantified noun phrase never spans one.
_SEGMENT_SPLIT_RE = re.compile(r"[.,;:!?\n–—]")
_TOKEN_RE = re.compile(r"[a-z]+|\d+")
# Words that end the look-ahead window. The partitives ("a row OF circles", "three OF the
# circles") matter most: the noun after them is not the noun the quantity counts.
_WINDOW_STOP_WORDS: frozenset[str] = frozenset(
    {
        "above",
        "along",
        "and",
        "around",
        "at",
        "because",
        "below",
        "beside",
        "between",
        "but",
        "each",
        "for",
        "from",
        "in",
        "inside",
        "near",
        "next",
        "of",
        "on",
        "onto",
        "or",
        "outside",
        "over",
        "per",
        "that",
        "to",
        "under",
        "which",
        "while",
        "with",
        "within",
    }
)


@dataclass
class CountClaims:
    """Integer object counts a PERCEPTION description asserts, for CV auditing.

    Only unambiguous claims are kept (see :func:`extract_count_claims`), so an empty
    result means "the description asserted nothing parseable", never "zero objects".

    Attributes:
        by_colour: colour word → the count asserted for it.
        by_shape: shape word → the count asserted for it.
        dropped: keys that WERE quantified but were omitted because the description gave
            them two different counts. Kept so an audit can tell "said nothing" apart
            from "contradicted itself".
    """

    by_colour: dict[str, int] = field(default_factory=dict)
    by_shape: dict[str, int] = field(default_factory=dict)
    dropped: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-able summary for the audit record."""
        return {
            "by_colour": dict(self.by_colour),
            "by_shape": dict(self.by_shape),
            "dropped": list(self.dropped),
        }


def _as_quantity(token: str) -> int | None:
    """Read one token as an exact count, or ``None`` if it is not one.

    Args:
        token: a lower-cased word or digit run.

    Returns:
        The integer it states, or ``None`` (not a quantity, or implausibly large).
    """
    if token.isdigit():
        value = int(token)
        return value if value <= _MAX_PLAUSIBLE_COUNT else None
    return _NUMBER_WORDS.get(token)


def _quantified_windows(segment: str) -> list[tuple[int, list[str]]]:
    """Pair each exact quantity in a segment with the tokens it plausibly quantifies.

    A window runs from just after the quantity to the next quantity (so "three red
    circles and two blue squares" splits cleanly), capped at :data:`_WINDOW_TOKENS` and
    cut short by any :data:`_WINDOW_STOP_WORDS` token.

    Args:
        segment: one lower-cased, punctuation-free-ish clause.

    Returns:
        ``(quantity, window tokens)`` pairs in order of appearance.
    """
    tokens = _TOKEN_RE.findall(segment)
    quantities = [(i, q) for i, t in enumerate(tokens) if (q := _as_quantity(t)) is not None]
    windows: list[tuple[int, list[str]]] = []
    for j, (i, quantity) in enumerate(quantities):
        stop = quantities[j + 1][0] if j + 1 < len(quantities) else len(tokens)
        window: list[str] = []
        for token in tokens[i + 1 : min(stop, i + 1 + _WINDOW_TOKENS)]:
            if token in _WINDOW_STOP_WORDS:
                break
            window.append(token)
        windows.append((quantity, window))
    return windows


def _vocab_hits(window: list[str], vocab: frozenset[str]) -> set[str]:
    """Canonical vocabulary words present in a window, singularising plurals.

    Args:
        window: lower-cased tokens.
        vocab: the singular vocabulary to match against.

    Returns:
        The set of canonical (alias-resolved) words found.
    """
    hits: set[str] = set()
    for token in window:
        # Only ever strip a real plural suffix: a blind token[:-2] would read "linear"
        # as "line" and invent a claim.
        candidates = [token]
        if token.endswith("s"):
            candidates.append(token[:-1])
        if token.endswith("es"):
            candidates.append(token[:-2])
        for candidate in candidates:
            if candidate in vocab:
                hits.add(_WORD_ALIASES.get(candidate, candidate))
                break
    return hits


def extract_count_claims(sections: PerceptionSections) -> CountClaims:
    """Extract the per-colour and per-shape counts a PERCEPTION description asserts.

    Only SCENE and INVENTORY are read: LAYOUT states grid DIMENSIONS ("a 3×3 board") and
    SYMBOLS quotes digits verbatim, and neither is a claim about how many objects exist.

    Conservative by design — a claim is dropped, never guessed, whenever the quantity is
    hedged ("several", "about four", "two or three", "~5"), the article is used instead of
    a number ("a red circle"), the window names more than one colour or more than one
    shape, or the description asserts two different counts for the same key.

    Args:
        sections: the parsed sections (see :func:`parse_perception_sections`).

    Returns:
        A :class:`CountClaims` holding only the unambiguous assertions.
    """
    colours: dict[str, set[int]] = {}
    shapes: dict[str, set[int]] = {}
    for text in (sections.scene, sections.inventory):
        for segment in _SEGMENT_SPLIT_RE.split(text.lower()):
            if not segment.strip() or _HEDGE_RE.search(segment) or _APPROX_RE.search(segment):
                continue
            for quantity, window in _quantified_windows(segment):
                for vocab, sink in ((_COLOUR_WORDS, colours), (_SHAPE_WORDS, shapes)):
                    found = _vocab_hits(window, vocab)
                    if len(found) == 1:  # two colours in one window -> which is counted?
                        sink.setdefault(found.pop(), set()).add(quantity)

    dropped: list[str] = []
    kept: list[dict[str, int]] = []
    for claimed in (colours, shapes):
        agreed: dict[str, int] = {}
        for key, values in sorted(claimed.items()):
            if len(values) == 1:
                agreed[key] = values.pop()
            else:
                dropped.append(key)
        kept.append(agreed)
    return CountClaims(by_colour=kept[0], by_shape=kept[1], dropped=tuple(dropped))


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
