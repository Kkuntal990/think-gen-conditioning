"""Tests for the VLM-conditioning prompt + tap-layer config (dim-independent)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from think_gen.conditioning import (
    CACHE_SCHEMA_VERSION,
    REASONING_REGIONS,
    PromptVariant,
    TapConfig,
    TapPolicy,
    TokenRegion,
    answer_after_think,
    build_messages,
    cache_path_for,
    final_state_caption,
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
