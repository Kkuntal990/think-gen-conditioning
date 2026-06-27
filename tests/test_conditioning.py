"""Tests for the VLM-conditioning prompt + tap-layer config (dim-independent)."""

from __future__ import annotations

from pathlib import Path

import pytest

from think_gen.conditioning import (
    CACHE_SCHEMA_VERSION,
    PromptVariant,
    TapConfig,
    TapPolicy,
    TokenRegion,
    build_messages,
    cache_path_for,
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
