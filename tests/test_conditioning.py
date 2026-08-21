"""Tests for the VLM-conditioning prompt + tap-layer config (dim-independent)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from think_gen.conditioning import (
    CACHE_SCHEMA_VERSION,
    REASONING_REGIONS,
    PerceptionSections,
    PromptVariant,
    TapConfig,
    TapPolicy,
    TokenRegion,
    answer_after_think,
    build_messages,
    cache_path_for,
    extract_count_claims,
    final_state_caption,
    parse_perception_sections,
    reasoning_token_mask,
    resolve_tap_layers,
)

PROMPT = "Navigate the agent through the maze to the green goal."
IMG = "G-1/task/00000000/first_frame.png"


# --------------------------------------------------------------------------- #
# prompt builder
# --------------------------------------------------------------------------- #
def test_planning_messages_have_system_image_and_task() -> None:
    msgs = build_messages(PROMPT, IMG, PromptVariant.PLANNING)
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[-1]["content"]
    assert user[0] == {"type": "image", "image": IMG}
    assert PROMPT in user[1]["text"]
    assert "final configuration" in user[1]["text"]


def test_minimal_has_no_system_and_bare_task() -> None:
    msgs = build_messages(PROMPT, IMG, PromptVariant.MINIMAL)
    assert [m["role"] for m in msgs] == ["user"]
    assert msgs[0]["content"][1]["text"] == PROMPT


def test_description_variant_grounds_without_planning() -> None:
    msgs = build_messages(PROMPT, IMG, PromptVariant.DESCRIPTION)
    assert msgs[0]["role"] == "system"
    assert "Describe" in msgs[-1]["content"][1]["text"]


# --------------------------------------------------------------------------- #
# tap-layer policy
# --------------------------------------------------------------------------- #
def test_thinkjepa_reproduces_anchor_set_at_depth_28() -> None:
    # 28-layer model: hidden_states indices 0..28, final == 28 is excluded.
    assert resolve_tap_layers(28, TapPolicy.THINKJEPA) == [0, 4, 8, 12, 16, 20, 24, 27]


def test_multi_no_final_excludes_final_and_spans_ends() -> None:
    layers = resolve_tap_layers(28, TapPolicy.MULTI_NO_FINAL, count=8)
    assert len(layers) == 8
    assert layers[0] == 0
    assert max(layers) == 27  # never the final output index (28)


def test_multi_with_final_includes_final_and_spans_ends() -> None:
    layers = resolve_tap_layers(36, TapPolicy.MULTI_WITH_FINAL, count=8)
    assert len(layers) == 8
    assert layers[0] == 0
    assert max(layers) == 36  # the final output index IS included (100k-run requirement)
    assert resolve_tap_layers(36, TapPolicy.MULTI_WITH_FINAL, count=1) == [36]


def test_third_to_last_and_final_singletons() -> None:
    assert resolve_tap_layers(28, TapPolicy.THIRD_TO_LAST) == [26]
    assert resolve_tap_layers(28, TapPolicy.FINAL) == [28]


def test_count_one_returns_near_final() -> None:
    assert resolve_tap_layers(36, TapPolicy.MULTI_NO_FINAL, count=1) == [35]


@pytest.mark.parametrize("bad", [0, -1])
def test_bad_depth_raises(bad: int) -> None:
    with pytest.raises(ValueError):
        resolve_tap_layers(bad, TapPolicy.MULTI_NO_FINAL)


def test_bad_count_raises() -> None:
    with pytest.raises(ValueError):
        resolve_tap_layers(28, TapPolicy.MULTI_NO_FINAL, count=0)


# --------------------------------------------------------------------------- #
# TapConfig
# --------------------------------------------------------------------------- #
def test_tapconfig_resolve_and_serialise() -> None:
    cfg = TapConfig().resolve(num_hidden_layers=36)
    assert cfg.tap_layers and max(cfg.tap_layers) == 35
    d = cfg.to_dict()
    assert d["schema_version"] == CACHE_SCHEMA_VERSION
    assert d["prompt_variant"] == "planning"  # enum serialised to its value
    assert d["policy"] == "multi_no_final"
    assert d["tap_layers"] == cfg.tap_layers


def test_cache_path_mirrors_video_path() -> None:
    # The extractor (writer) and connector (reader) must agree on this mapping.
    root = Path("/outputs/vbvr/vlm_cache/run1")
    vid = "G-1_object_trajectory/task/00000000/ground_truth.mp4"
    assert cache_path_for(root, vid) == root / "G-1_object_trajectory/task/00000000/ground_truth.pt"


def test_token_region_values_are_stable() -> None:
    # The connector reads these int codes back from int8 — they must not drift.
    assert (TokenRegion.OTHER, TokenRegion.IMAGE, TokenRegion.INSTRUCTION, TokenRegion.THINK) == (
        0,
        1,
        2,
        3,
    )


# --------------------------------------------------------------------------- #
# reasoning-only token mask
# --------------------------------------------------------------------------- #
def test_reasoning_regions_default_is_think_only() -> None:
    # Cache forensics: the answer's hiddens are NOT tapped, so THINK is the whole
    # reasoning set. Guard the default so the connector's masking stays correct.
    assert REASONING_REGIONS == (TokenRegion.THINK,)


def test_reasoning_token_mask_keeps_think_drops_image_instruction() -> None:
    region = torch.tensor([0, 1, 2, 3, 1, 3, 2])  # OTHER/IMAGE/INSTRUCTION/THINK mix
    m = reasoning_token_mask(region)
    assert m.dtype == torch.bool
    assert m.tolist() == [False, False, False, True, False, True, False]


def test_reasoning_token_mask_1d_shape_preserved() -> None:
    region = torch.tensor([3, 3, 3])
    m = reasoning_token_mask(region)
    assert m.shape == (3,)
    assert bool(m.all())  # every token is THINK → all kept


def test_reasoning_token_mask_batched_shape_preserved() -> None:
    region = torch.tensor([[3, 1, 2], [1, 3, 3]])
    m = reasoning_token_mask(region)
    assert m.shape == (2, 3)
    assert m.tolist() == [[True, False, False], [False, True, True]]


def test_reasoning_token_mask_custom_regions() -> None:
    region = torch.tensor([0, 1, 2, 3])
    m = reasoning_token_mask(region, regions=(TokenRegion.IMAGE, TokenRegion.THINK))
    assert m.tolist() == [False, True, False, True]


def test_reasoning_token_mask_empty_regions_keeps_nothing() -> None:
    region = torch.tensor([0, 1, 2, 3])
    m = reasoning_token_mask(region, regions=())
    assert m.dtype == torch.bool
    assert not bool(m.any())


# --------------------------------------------------------------------------- #
# answer parsing (used by generate_plan_text.py + validated by the solve-rate test)
# --------------------------------------------------------------------------- #
def test_answer_after_think_takes_last_close():
    raw = "<think>a</think>mid<think>b</think>  FINAL FRAME: done.  "
    assert answer_after_think(raw) == "FINAL FRAME: done."


def test_answer_after_think_unclosed_returns_whole_text():
    raw = "<think>still reasoning, hit the cap"
    assert answer_after_think(raw) == raw.strip()


def test_final_state_caption_prefers_summary_slot():
    ans = (
        "FINAL FRAME: the cube rests on the shelf. "
        "KEY STEPS: it slides right. "
        "SUMMARY: the cube sits on the shelf."
    )
    assert final_state_caption(ans) == "the cube sits on the shelf."


def test_final_state_caption_falls_back_to_final_frame_section():
    ans = "FINAL FRAME: the ball is at the bottom. KEY STEPS: it rolls down."
    assert final_state_caption(ans) == "the ball is at the bottom."


def test_final_state_caption_vlwm_final_world_state():
    ans = "GOAL: move it. ROLLOUT: it moves. FINAL WORLD-STATE: the box is left of the cone."
    out = final_state_caption(ans, PromptVariant.VLWM)
    assert out == "the box is left of the cone."


def test_final_state_caption_description_passthrough():
    ans = "A red cube on a table."
    assert final_state_caption(ans, PromptVariant.DESCRIPTION) == ans


def test_final_state_caption_no_markers_returns_whole_answer():
    ans = "the object ends up near the top-right corner"
    assert final_state_caption(ans) == ans


# --------------------------------------------------------------------------- #
# ENDSTATE_ORACLE — the oracle-plan ceiling generator.
# --------------------------------------------------------------------------- #
# The oracle arm is only interpretable if the oracle text differs from the deployed
# ENDSTATE text in CONTENT CORRECTNESS ONLY. These tests lock that invariant: if
# someone edits one prompt's output schema and not the other, the ceiling silently
# stops being comparable to the 0.5704 baseline and the experiment measures nothing.


def _output_schema(user_template: str) -> str:
    """The output-format half of a user prompt (everything from the first section on)."""
    marker = "First, the FINAL FRAME:"
    assert marker in user_template
    return user_template[user_template.index(marker) :]


def test_endstate_oracle_output_schema_is_byte_identical_to_endstate():
    from think_gen.conditioning import ENDSTATE_ORACLE_USER, ENDSTATE_USER

    assert _output_schema(ENDSTATE_ORACLE_USER) == _output_schema(ENDSTATE_USER)


def test_endstate_oracle_differs_from_endstate_only_in_the_preamble():
    from think_gen.conditioning import ENDSTATE_ORACLE_USER, ENDSTATE_USER

    assert ENDSTATE_ORACLE_USER != ENDSTATE_USER
    # ENDSTATE asks the model to predict; the oracle tells it the answer is image 2.
    assert "Think through the full solution." in ENDSTATE_USER
    assert "Think through the full solution." not in ENDSTATE_ORACLE_USER
    assert "ACTUAL FINAL frame" in ENDSTATE_ORACLE_USER


def test_endstate_oracle_system_shows_rather_than_hides_the_final_frame():
    from think_gen.conditioning import ENDSTATE_ORACLE_SYSTEM, ENDSTATE_SYSTEM

    assert "every later frame is hidden" in ENDSTATE_SYSTEM
    assert "every later frame is hidden" not in ENDSTATE_ORACLE_SYSTEM
    assert "ACTUAL FINAL frame" in ENDSTATE_ORACLE_SYSTEM


def test_endstate_oracle_emits_one_image_content_per_frame_in_order():
    msgs = build_messages(PROMPT, ["first.png", "final.png"], PromptVariant.ENDSTATE_ORACLE)
    content = msgs[-1]["content"]
    images = [c["image"] for c in content if c["type"] == "image"]
    assert images == ["first.png", "final.png"]


def test_endstate_oracle_answer_parses_through_the_summary_slot():
    # The composition pipeline keys off these literal labels; DIFF_CEILING would not
    # emit them, which is precisely why it is unusable as the oracle generator.
    ans = (
        "FINAL FRAME: the token rests in the top-left cell. "
        "KEY STEPS: it slides up, then left. "
        "SUMMARY: the token sits in the top-left cell."
    )
    assert final_state_caption(ans, PromptVariant.ENDSTATE_ORACLE) == (
        "the token sits in the top-left cell."
    )


# --------------------------------------------------------------------------- #
# PERCEPTION — the prompt, its section parser, and the countable-claim auditor.
# --------------------------------------------------------------------------- #
# PERCEPTION is the perception-signal pivot (BindWeave 2510.00438 / ELLA 2403.05135):
# it must describe the FIRST FRAME ONLY and predict nothing, or it collapses back into
# the plan variants whose content the DiT already has. These tests lock the two clauses
# that carry that contract, plus the SCENE-first ordering umT5's silent 512-token
# truncation depends on.

# Emission order is SCENE -> LAYOUT -> SYMBOLS -> INVENTORY (least-redundant-with-the-
# VAE-latent first, so umT5's silent 512-token cut eats the APPEARANCE section).
PERCEPTION_ANSWER = (
    "SCENE: A white board holds 3 red circles and 2 blue squares.\n"
    "LAYOUT: The board is a 3x3 grid; the circles occupy the top row.\n"
    "SYMBOLS: The digit '4' is printed in the bottom-right corner.\n"
    "INVENTORY: The first red circle is small and sits in the top-left cell. "
    "The blue squares are large and sit along the bottom row."
)


def test_perception_round_trips_through_the_enum() -> None:
    assert PromptVariant("perception") is PromptVariant.PERCEPTION
    assert PromptVariant.PERCEPTION.value == "perception"


def test_perception_messages_have_system_one_image_and_task() -> None:
    msgs = build_messages(PROMPT, IMG, PromptVariant.PERCEPTION)
    assert [m["role"] for m in msgs] == ["system", "user"]
    content = msgs[-1]["content"]
    assert len(content) == 2
    assert content[0] == {"type": "image", "image": IMG}
    assert content[1]["type"] == "text"
    assert PROMPT in content[1]["text"]  # the task is present, for VOCABULARY only


def test_perception_accepts_a_frame_list_in_order() -> None:
    # The deployed arm passes ONE frame (it must not see the future); the list path is
    # build_messages' shared contract and must still order the frames as given.
    msgs = build_messages(PROMPT, [IMG, "second.png"], PromptVariant.PERCEPTION)
    content = msgs[-1]["content"]
    assert [c["image"] for c in content if c["type"] == "image"] == [IMG, "second.png"]
    assert content[-1]["type"] == "text"


def test_perception_prompt_forbids_prediction_and_doing_the_task() -> None:
    from think_gen.conditioning import PERCEPTION_SYSTEM, PERCEPTION_USER

    assert "do NOT plan and do NOT predict" in PERCEPTION_SYSTEM
    assert "Do NOT perform the task" in PERCEPTION_SYSTEM
    assert "do NOT carry it out" in PERCEPTION_USER
    assert "Say nothing about what happens next." in PERCEPTION_USER


def test_perception_prompt_bans_present_tense_plan_content_not_just_future_tense() -> None:
    """Adversarial-review S2 regression.

    The first draft banned only FUTURE TENSE, so a present-tense plan ("the middle peg is
    free to use as a spare", "an arrow indicating the direction the discs should travel")
    was fully compliant. Every clause below closes one observed leak form.
    """
    from think_gen.conditioning import PERCEPTION_SYSTEM, PERCEPTION_USER

    for banned in (
        "what any object should or must do",
        "which object is a goal, target or destination",
        "what rule or constraint applies",
        "whether a route or a move is possible",
        "what a marking means or instructs",
    ):
        assert banned in PERCEPTION_SYSTEM, banned
    # The generalising clause — the only one that covers leak forms we did not enumerate,
    # and the one that also blocks pure re-expression of the task text.
    assert (
        "checkable against this one frame by someone who can see it but has not been told "
        "what the task is" in PERCEPTION_SYSTEM
    )
    # SYMBOLS invited interpretation ("arrows ... quoted exactly"); it must not any more.
    assert "never what it means or instructs" in PERCEPTION_USER


def test_perception_binding_stops_at_the_noun_and_does_not_demand_every_noun() -> None:
    """Adversarial-review S1 regression.

    VBVR task nouns are often ROLE nouns ("goal", "target"). Demanding that EVERY task
    noun be bound to something visible mandates emitting the end state in present tense.
    Bind the noun to the object, then stop.
    """
    from think_gen.conditioning import PERCEPTION_SYSTEM

    assert "call it by the task's exact noun" in PERCEPTION_SYSTEM
    assert "Bind the noun to the object and stop there" in PERCEPTION_SYSTEM
    assert "do not say what the object is for, where it belongs, or what should reach it" in (
        PERCEPTION_SYSTEM
    )
    # The unachievable clause must be GONE: a compliant model discharged it by describing
    # where a not-yet-present object WOULD be.
    assert "every noun in the task is bound to something visible" not in PERCEPTION_SYSTEM
    assert "if a noun the task uses names nothing visible" in PERCEPTION_SYSTEM.lower()


def test_perception_prefers_an_unclear_count_to_a_wrong_one() -> None:
    """Adversarial-review S6: completeness pressure lands where accuracy is worst.

    The hedge wording is named explicitly so it hits the extractor's hedge vocabulary
    (``at least N`` -> _APPROX_RE, ``unclear`` -> _HEDGE_RE), which DROPS the claim. An
    unprompted phrasing such as "I cannot count these" matches neither.
    """
    from think_gen.conditioning import PERCEPTION_SYSTEM

    assert "Count carefully and state every count explicitly" in PERCEPTION_SYSTEM
    assert "better to say a count is unclear than to state a wrong number" in PERCEPTION_SYSTEM
    assert "at least N" in PERCEPTION_SYSTEM


def test_perception_prompt_demands_prose_but_permits_the_section_labels() -> None:
    from think_gen.conditioning import ENDSTATE_SYSTEM, PERCEPTION_SYSTEM

    # 2408.02442: format restrictions degrade the model, so both variants demand prose.
    assert "plain natural-language prose — never JSON, tables" in PERCEPTION_SYSTEM
    assert "plain natural-language prose — never JSON, tables" in ENDSTATE_SYSTEM
    # Adversarial-review S7: PERCEPTION diverges deliberately — "bullet keys" read as
    # banning the four labels the parser needs, so it says "bullet lists" and then names
    # the labels as the one permitted structure. The parser depends on that shape.
    assert "bullet keys" not in PERCEPTION_SYSTEM
    assert "The only structure is the four section labels" in PERCEPTION_SYSTEM
    assert "at the start of its own line" in PERCEPTION_SYSTEM


def test_perception_user_orders_sections_least_redundant_first() -> None:
    """Adversarial-review S3: order by redundancy with the first-frame VAE latent.

    umT5 truncates SILENTLY at 512 tokens, so the tail is what gets deleted. INVENTORY is
    colour/shape/size = APPEARANCE, which the latent already carries; LAYOUT and SYMBOLS
    are the symbol-table content nothing else in the conditioning states. So INVENTORY
    goes LAST and is additionally capped by a grouping rule and a word budget.
    """
    from think_gen.conditioning import PERCEPTION_SECTION_NAMES, PERCEPTION_USER

    order = [PERCEPTION_USER.index(s) for s in ("SCENE", "LAYOUT", "SYMBOLS", "INVENTORY")]
    assert order == sorted(order)
    # The parser cursor advances monotonically, so the tuple MUST match emission order.
    assert PERCEPTION_SECTION_NAMES == ("scene", "layout", "symbols", "inventory")
    assert "never one clause each" in PERCEPTION_USER  # grouping cap
    assert "under 150 words" in PERCEPTION_USER  # hard budget
    assert "no preamble" in PERCEPTION_USER  # keeps SCENE genuinely first


def test_perception_sections_split_a_well_formed_answer() -> None:
    sec = parse_perception_sections(PERCEPTION_ANSWER)
    assert sec.scene == "A white board holds 3 red circles and 2 blue squares."
    assert sec.inventory.startswith("The first red circle is small")
    assert sec.inventory.endswith("along the bottom row.")
    assert sec.layout == "The board is a 3x3 grid; the circles occupy the top row."
    assert sec.symbols == "The digit '4' is printed in the bottom-right corner."
    assert not sec.is_empty()
    assert sec.to_dict()["scene"] == sec.scene


def test_perception_sections_strip_a_closed_think_trace() -> None:
    raw = f"<think>counting the circles: 1, 2, 3</think>\n{PERCEPTION_ANSWER}"
    assert parse_perception_sections(raw) == parse_perception_sections(PERCEPTION_ANSWER)


def test_perception_sections_missing_sections_are_empty_never_raise() -> None:
    sec = parse_perception_sections("SCENE: Two blue balls rest on a table.")
    assert sec.scene == "Two blue balls rest on a table."
    assert (sec.inventory, sec.layout, sec.symbols) == ("", "", "")
    assert parse_perception_sections("").is_empty()
    assert parse_perception_sections("prose with no labels at all").is_empty()


def test_perception_sections_survive_an_unclosed_think_block() -> None:
    # Hitting the token cap mid-reasoning leaves no answer span; answer_after_think
    # returns the whole completion, and line-anchored labels inside it must still parse
    # (the AUDIT path needs them). Using such a record as CONDITIONING is a separate
    # question, answered fail-closed — see the final_state_caption test below.
    raw = "<think>counting the circles\nSCENE: two red circles so far, still checking the"
    sec = parse_perception_sections(raw)
    assert sec.scene.startswith("two red circles so far")
    assert (sec.inventory, sec.layout, sec.symbols) == ("", "", "")


def test_perception_caption_fails_closed_on_a_truncated_reasoning_trace() -> None:
    """Adversarial-review S4 regression — the leak that silently rebuilds the plan arm.

    When ``</think>`` never closes, ``answer_after_think`` returns the WHOLE completion,
    and for a Thinking model on a maze frame that text IS a plan. The 8B arm hit the
    thinking cap on 98.1% of clips, so this is the common case, not the tail. The vLLM
    extractor already returns an empty answer here; the library must agree.
    """
    from think_gen.conditioning import answer_is_truncated_trace, final_state_caption

    trace = "<think>The agent must move right twice to reach the green goal, so"
    assert answer_is_truncated_trace(trace)
    assert final_state_caption(trace, PromptVariant.PERCEPTION) == ""
    # The generator's authoritative answer_closed flag overrides, even when the raw text
    # carries no <think> remnant (vLLM's reasoning parser strips the opening tag).
    assert final_state_caption("plan-shaped prose", PromptVariant.PERCEPTION, False) == ""
    # A well-formed answer is still returned whole.
    assert final_state_caption(PERCEPTION_ANSWER, PromptVariant.PERCEPTION) == PERCEPTION_ANSWER
    assert (
        final_state_caption(PERCEPTION_ANSWER, PromptVariant.PERCEPTION, True) == PERCEPTION_ANSWER
    )


def test_perception_sections_markdown_headers_and_lead_ins() -> None:
    raw = (
        "**SCENE**: A board holds two green stars.\n"
        "Then, the **LAYOUT**: A 1x2 row.\n"
        "Finally, the SYMBOLS: none.\n"
        "INVENTORY: Both stars are small."
    )
    sec = parse_perception_sections(raw)
    assert sec.scene == "A board holds two green stars."  # no dangling "Then, the"
    assert sec.layout == "A 1x2 row."
    assert sec.symbols == "none."
    assert sec.inventory == "Both stars are small."


def test_perception_header_regex_is_not_hijacked_by_em_dash_prose() -> None:
    """Adversarial-review S5 regression.

    The first pattern accepted a dash or end-of-line as the header separator and was not
    line-anchored. This model family emits em dashes constantly, so ordinary prose stole
    section slots: "sitting in a tidy layout - centred in the bottom row" split INVENTORY
    mid-clause, and "a brightly lit scene - a wooden table" claimed SCENE outright.
    """
    raw = (
        "SCENE: A board holds three tiles.\n"
        "LAYOUT: A 3x1 row - the tiles are evenly spaced.\n"
        "INVENTORY: The third is a green triangle sitting in a tidy layout - "
        "centred in the bottom row."
    )
    sec = parse_perception_sections(raw)
    assert sec.scene == "A board holds three tiles."
    # The in-prose "layout -" must NOT re-open the LAYOUT section.
    assert sec.layout == "A 3x1 row - the tiles are evenly spaced."
    assert sec.inventory.endswith("centred in the bottom row.")
    # A bare prose mention with no colon claims nothing.
    assert parse_perception_sections(
        "The image shows a brightly lit scene - a wooden table viewed from above."
    ).is_empty()


def test_count_claims_parse_digits() -> None:
    claims = extract_count_claims(parse_perception_sections(PERCEPTION_ANSWER))
    assert claims.by_colour == {"red": 3, "blue": 2}
    assert claims.by_shape == {"circle": 3, "square": 2}
    assert claims.dropped == ()
    assert claims.to_dict()["by_shape"] == {"circle": 3, "square": 2}


def test_count_claims_parse_number_words() -> None:
    sec = PerceptionSections(scene="There are three green triangles and one yellow star.")
    claims = extract_count_claims(sec)
    assert claims.by_colour == {"green": 3, "yellow": 1}
    assert claims.by_shape == {"triangle": 3, "star": 1}


def test_count_claims_omit_ambiguous_phrasing() -> None:
    sec = PerceptionSections(
        scene=(
            "There are several red circles, about four blue squares, and two or three green stars."
        ),
        # A bare article is not an enumeration — reading "a" as 1 would be a guess.
        inventory="A purple triangle sits in the corner.",
    )
    claims = extract_count_claims(sec)
    assert claims.by_colour == {}
    assert claims.by_shape == {}
    assert claims.dropped == ()


def test_count_claims_parse_zero() -> None:
    sec = PerceptionSections(scene="There are no yellow stars and zero blue squares.")
    claims = extract_count_claims(sec)
    # 0 is an assertion, not an absence — the auditor must be able to score it.
    assert claims.by_colour == {"yellow": 0, "blue": 0}
    assert claims.by_shape == {"star": 0, "square": 0}


def test_count_claims_drop_a_key_the_answer_contradicts_itself_on() -> None:
    sec = PerceptionSections(
        scene="There are three red circles.",
        inventory="Two red squares sit along the bottom row.",
    )
    claims = extract_count_claims(sec)
    assert "red" not in claims.by_colour  # 3 and 2 — unresolvable, so omitted
    assert claims.dropped == ("red",)
    assert claims.by_shape == {"circle": 3, "square": 2}


def test_count_claims_ignore_layout_dimensions_and_quoted_symbols() -> None:
    # A "3x3 grid" is a dimension and a quoted "5" is a glyph; neither counts objects.
    sec = PerceptionSections(
        scene="A board holds four white tiles.",
        layout="The board is a 3x3 grid of 9 cells.",
        symbols="The digits '5' and '7' are printed on two black squares.",
    )
    claims = extract_count_claims(sec)
    assert claims.by_colour == {"white": 4}
    assert claims.by_shape == {"tile": 4}
