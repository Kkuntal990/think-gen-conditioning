"""Tests for the perception plan-leakage screen."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "perception_leak_check",
    Path(__file__).parent.parent / "scripts/analysis/perception_leak_check.py",
)
plc = importlib.util.module_from_spec(spec)
# Register before exec: @dataclass resolves string annotations (PEP 563) by looking the
# defining module up in sys.modules, and crashes on None if it was never registered.
sys.modules[spec.name] = plc
spec.loader.exec_module(plc)

CLEAN = (
    "SCENE: a plain light gray background containing three objects.\n"
    "LAYOUT: a 3x3 grid; the blue dot sits in row 1, column 1, next to a red square.\n"
    "SYMBOLS: none\n"
    "INVENTORY: one blue dot, one red square, one green triangle of medium size."
)


def _cats(text: str) -> set[str]:
    return {c for c, _, _, _ in plc.scan_answer(text)}


def test_clean_description_is_not_flagged():
    assert plc.scan_answer(CLEAN) == []


def test_next_to_is_spatial_not_temporal():
    """'next to' is the single most common false positive in layout description."""
    assert _cats("the square sits next to the circle") == set()
    assert "prediction" in _cats("the square moves next, then stops")


def test_future_tense_is_flagged():
    assert "prediction" in _cats("the ball will bounce off the wall")


def test_end_state_language_is_flagged():
    assert "prediction" in _cats("the clip ends with the dot at the center")
    assert "prediction" in _cats("the final position is the top-left cell")


def test_goal_naming_is_flagged():
    assert "goal" in _cats("the green square is the goal")
    assert "goal" in _cats("the target cell is marked with an X")


def test_instruction_language_is_flagged():
    assert "instruction" in _cats("the agent should move upward")
    assert "instruction" in _cats("the dot must reach the far side")


def test_rule_language_is_flagged():
    assert "rule" in _cats("the rule is that walls block movement")
    assert "rule" in _cats("the agent cannot cross the barrier")


def test_solution_language_is_flagged():
    assert "solution" in _cats("the route runs left then down")
    assert "solution" in _cats("the correct answer is the third shape")


def test_scan_reports_context_around_the_match():
    hits = plc.scan_answer("the ball will bounce")
    assert hits
    _, _, _, ctx = hits[0]
    assert "bounce" in ctx


def test_report_counts_and_threshold(tmp_path):
    rows = [
        {"video": "G-1_x/t/c0/gt.mp4", "answer_text": CLEAN},
        {"video": "G-1_x/t/c1/gt.mp4", "answer_text": CLEAN},
        {"video": "G-2_y/t/c0/gt.mp4", "answer_text": "the ball will bounce off the wall"},
    ]
    rep = plc.build_report(rows, "test", max_leak_frac=0.5, show=5)
    assert rep.n_rows == 3
    assert rep.n_flagged == 1
    assert abs(rep.leak_frac - 1 / 3) < 1e-4  # the report rounds to 4dp
    assert rep.passed is True
    # localisation: the flagged family is G-2, not G-1
    assert rep.by_family_frac["G-1_x"] == 0.0
    assert rep.by_family_frac["G-2_y"] == 1.0

    strict = plc.build_report(rows, "test", max_leak_frac=0.1, show=5)
    assert strict.passed is False


def test_empty_answers_are_excluded_from_the_denominator():
    """A fail-closed empty answer is a truncation problem, not a leak; do not dilute."""
    rows = [
        {"video": "G-1_x/t/c0/gt.mp4", "answer_text": ""},
        {"video": "G-1_x/t/c1/gt.mp4", "answer_text": "the ball will bounce"},
    ]
    rep = plc.build_report(rows, "test", max_leak_frac=0.9, show=5)
    assert rep.n_empty == 1
    assert rep.n_flagged == 1
    assert rep.leak_frac == 1.0


def test_load_rows_reads_a_directory(tmp_path):
    (tmp_path / "shard-000.jsonl").write_text(
        json.dumps({"video": "G-1/t/c/gt.mp4", "answer_text": CLEAN}) + "\n", encoding="utf-8"
    )
    (tmp_path / "shard-001.jsonl").write_text(
        json.dumps({"video": "G-2/t/c/gt.mp4", "answer_text": CLEAN}) + "\n", encoding="utf-8"
    )
    assert len(plc.load_rows(tmp_path)) == 2


def test_report_round_trips_to_json():
    rep = plc.build_report(
        [{"video": "G-1/t/c/gt.mp4", "answer_text": CLEAN}], "test", 0.05, show=1
    )
    assert json.loads(json.dumps(rep.to_dict()))["passed"] is True


# --- false positives observed in real stratified output (2026-08-25) ------------------
# Each of these was flagged by the first version of the screen and is spatial, not
# temporal. A screen whose hits are all noise gets ignored, which is the same as no gate.


def test_spatial_end_of_is_not_a_prediction():
    assert _cats("a black rightward arrow at the end of the x-axis") == set()
    assert _cats("small caps sit at the ends of the bars") == set()


def test_adjacent_to_the_next_is_spatial():
    assert _cats("each square positioned adjacent to the next from left to right") == set()


def test_end_state_verbs_are_still_flagged_after_the_exclusion():
    assert "prediction" in _cats("the clip ends with the dot centered")
    assert "prediction" in _cats("the motion concludes at the top-left")
    assert "prediction" in _cats("the ball moves next, then halts")
