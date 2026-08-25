"""Tests for the plan-augmented metadata builder."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "bpm", Path("scripts/data/build_plan_metadata.py").resolve()
)
bpm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bpm)

ANSWER = (
    "FINAL FRAME: the cube rests on the top shelf, blue side up. "
    "KEY STEPS: the arm lifts the cube; the arm swings right; the cube is placed. "
    "SUMMARY: the cube sits on the top shelf."
)


def test_section_extracts_each_field():
    assert bpm.section(ANSWER, "summary") == "the cube sits on the top shelf."
    assert bpm.section(ANSWER, "key steps").startswith("the arm lifts")
    assert "blue side up" in bpm.section(ANSWER, "final frame")
    # sections must not bleed into each other
    assert "SUMMARY" not in bpm.section(ANSWER, "key steps").upper()


def test_section_missing_returns_empty():
    assert bpm.section("no markers here", "summary") == ""


def test_strip_provenance_removes_initial_state_clause():
    t = "The triangle rests centered, having traveled upward off-screen and returned."
    assert "having traveled" not in bpm.strip_provenance(t)
    assert "triangle rests centered" in bpm.strip_provenance(t)


def test_strip_provenance_removes_where_once_stood():
    t = "A violet circle rests at the midpoint, where the two original circles once stood."
    assert "original" not in bpm.strip_provenance(t)


def test_strip_provenance_keeps_short_text_intact():
    # stripping must never nuke the sentence entirely
    t = "identical to its starting position."
    assert bpm.strip_provenance(t) == t


def test_strip_provenance_leaves_clean_text_alone():
    t = "Red circles surround the digit 1 and the digit 9."
    assert bpm.strip_provenance(t) == t


def test_compose_respects_char_cap():
    rng = random.Random(0)
    out = bpm.compose("P" * 200, "S" * 400, "T" * 4000, "high", rng, False, 900)
    assert len(out) <= 900


def test_compose_keeps_prompt_and_summary_when_capped():
    rng = random.Random(0)
    out = bpm.compose("TASKWORD", "SUMMARYWORD.", "X" * 5000, None, rng, False, 300)
    assert "TASKWORD" in out and "SUMMARYWORD" in out


def test_compose_summary_precedes_steps():
    rng = random.Random(1)
    out = bpm.compose("task", "the cube is up.", "the arm lifts it.", None, rng, False, 2000)
    assert out.index("cube is up") < out.index("arm lifts it")


def test_compose_drop_steps_omits_them():
    rng = random.Random(2)
    out = bpm.compose("task", "done.", "UNIQUESTEPTOKEN", None, rng, True, 2000)
    assert "UNIQUESTEPTOKEN" not in out


def test_compose_quality_tag_present_only_when_given():
    rng = random.Random(3)
    assert "Plan reliability" in bpm.compose("t", "s.", "", "low", rng, False, 500)
    assert "Plan reliability" not in bpm.compose("t", "s.", "", None, rng, False, 500)


def test_bin_label_is_ordered_and_bounded():
    assert bpm.bin_label(0.0) == bpm.QUALITY_BINS[0]
    assert bpm.bin_label(1.0) == bpm.QUALITY_BINS[-1]
    labels = [bpm.bin_label(x / 10) for x in range(11)]
    assert labels == sorted(labels, key=bpm.QUALITY_BINS.index)


def test_family_means_groups_by_first_path_segment():
    m = bpm.family_means({"A/x/1/g.mp4": 1.0, "A/y/2/g.mp4": 0.0, "B/z/1/g.mp4": 0.5})
    assert m["A"] == 0.5 and m["B"] == 0.5


def test_decap_preserves_acronyms_and_single_chars():
    assert bpm._decap("The cube sits.") == "the cube sits."
    assert bpm._decap("SUMMARYWORD.") == "SUMMARYWORD."
    assert bpm._decap("A ball rolls.") == "A ball rolls."  # 2nd char not lower
    assert bpm._decap("") == ""


def test_compose_never_emits_dangling_connective():
    rng = random.Random(0)
    # budget leaves almost no room for the STEPS clause -> it must be dropped, not stubbed
    out = bpm.compose("TASK", "SUMMARYWORD.", "X" * 5000, None, rng, False, 60)
    assert not out.rstrip().endswith(",")
    for lead in bpm.STEPS_LEADS:
        assert not out.rstrip().endswith(lead.rstrip())


def test_strip_provenance_removes_result_of_clause():
    t = (
        "A muted brownish-gray ball rests centered, the result of blue and brown spheres "
        "merging through equal-speed approach and subtractive color mixing."
    )
    out = bpm.strip_provenance(t)
    assert "result of" not in out
    assert "ball rests centered" in out


def test_strip_provenance_removes_formed_from_and_once():
    assert "formed from" not in bpm.strip_provenance(
        "One violet circle sits centrally, formed from the two approaching balls."
    )
    assert (
        "once"
        not in bpm.strip_provenance(
            "The shelf holds three books, once scattered across the floor."
        ).lower()
    )


def test_strip_provenance_does_not_eat_the_main_clause():
    # an outcome sentence that merely CONTAINS an origin word mid-sentence must survive
    t = "The starting gate is now open and the horse stands beyond it."
    assert bpm.strip_provenance(t) == t


# --------------------------------------------------------------------------- #
# Section boundaries must not leak the NEXT section's lead-in.
# --------------------------------------------------------------------------- #
# Caught on real oracle output: the prompt asks for "Then, the KEY STEPS:" and
# "Finally, a SUMMARY:", so a lookahead anchored on the bare label left a dangling
# article on the previous section -> "... now visible between them. The." shipped as
# conditioning text. Same code path feeds all 99,958 training plans.


def test_section_does_not_keep_the_next_sections_article():
    ans = (
        "FINAL FRAME: a red line sits between the two black lines. "
        "Then, the KEY STEPS: the line is drawn downward. "
        "Finally, a SUMMARY: a red line spans the gap."
    )
    assert bpm.section(ans, "final frame") == "a red line sits between the two black lines."
    assert bpm.section(ans, "key steps") == "the line is drawn downward."
    assert bpm.section(ans, "summary") == "a red line spans the gap."


@pytest.mark.parametrize(
    "lead", ["Then, the", "Then the", "Next, a", "Finally, the", "Second, the", "The", "A"]
)
def test_section_handles_each_observed_lead_in(lead):
    ans = f"FINAL FRAME: the cube rests low. {lead} KEY STEPS: it slides."
    assert bpm.section(ans, "final frame") == "the cube rests low."


def test_section_leaves_a_legitimate_trailing_word_alone():
    """Only dangling articles/connectives are stripped, never real content."""
    ans = "SUMMARY: the ball stops at the wall."
    assert bpm.section(ans, "summary") == "the ball stops at the wall."


def test_section_still_returns_empty_for_a_missing_label():
    assert bpm.section("no labels at all here", "key steps") == ""


def test_clean_tail_strips_article_carrying_a_period():
    """The real failure: the fragment ends in 'The.', so a bare \\s*$ anchor never matched."""
    assert bpm.clean_tail("the red line is visible between them. The.") == (
        "the red line is visible between them."
    )
    assert bpm.clean_tail("the cube rests low. Then, a") == "the cube rests low."
    assert bpm.clean_tail("it slides right. Finally,") == "it slides right."


def test_clean_tail_never_eats_real_content():
    for s in [
        "the ball stops at the wall.",
        "a red square sits in the corner.",
        "the marble rolls past the second gate.",
    ]:
        assert bpm.clean_tail(s) == s


def test_clean_tail_restores_terminal_punctuation():
    assert bpm.clean_tail("the ball stops at the wall").endswith(".")
    assert bpm.clean_tail("does it stop?") == "does it stop?"


def test_clean_tail_on_empty_stays_empty():
    assert bpm.clean_tail("") == ""
    assert bpm.clean_tail("  the ") == ""


# --- perception variant -------------------------------------------------------------
# The perception recipe exists because running perception text through the PLAN recipe
# framed a FIRST-frame description with a SUMMARY_LEAD ("The clip finishes with ..."),
# i.e. told Wan the video ends in the state it starts in, on 100% of augmented rows.

PERCEPTION_ANSWER = (
    "SCENE: a plain light gray background containing one object.\n"
    "LAYOUT: the object is centered horizontally and vertically.\n"
    "SYMBOLS: none\n"
    "INVENTORY: one red equilateral triangle of medium size at the center."
)


def test_split_perception_sections_returns_all_four_in_order():
    got = bpm.split_perception_sections(PERCEPTION_ANSWER)
    assert [name for name, _ in got] == ["scene", "layout", "symbols", "inventory"]
    # each chunk keeps its own label and does not bleed into the next
    scene = dict(got)["scene"]
    assert scene.startswith("SCENE:") and "LAYOUT" not in scene


def test_split_perception_sections_empty_without_headers():
    assert bpm.split_perception_sections("no labels at all") == []


def test_compose_perception_never_uses_an_end_state_lead():
    rng = random.Random(0)
    for _ in range(50):
        text = bpm.compose_perception("Move the object.", PERCEPTION_ANSWER, rng, 0.0, 2000)
        for lead in bpm.SUMMARY_LEADS:
            assert lead not in text, f"end-state lead {lead!r} leaked into perception text"
        assert any(lead in text for lead in bpm.PERCEPTION_LEADS)


def test_compose_perception_keeps_prompt_first_and_all_sections():
    rng = random.Random(1)
    text = bpm.compose_perception("Move the object.", PERCEPTION_ANSWER, rng, 0.0, 2000)
    assert text.startswith("Move the object.")
    for label in ("SCENE:", "LAYOUT:", "SYMBOLS:", "INVENTORY:"):
        assert label in text


def test_compose_perception_dropout_never_removes_the_symbol_table():
    """SCENE and INVENTORY carry the counts and identities the arm exists to supply."""
    rng = random.Random(2)
    dropped_any = False
    for _ in range(200):
        text = bpm.compose_perception("Move it.", PERCEPTION_ANSWER, rng, 1.0, 2000)
        assert "SCENE:" in text and "INVENTORY:" in text
        if "LAYOUT:" not in text or "SYMBOLS:" not in text:
            dropped_any = True
    assert dropped_any, "drop_frac=1.0 should have removed a droppable section"


def test_compose_perception_respects_char_cap():
    rng = random.Random(3)
    for cap in (60, 120, 240, 400):
        text = bpm.compose_perception("Move the object.", PERCEPTION_ANSWER, rng, 0.0, cap)
        assert len(text) <= cap, f"cap {cap} exceeded: {len(text)}"


def test_compose_perception_falls_back_to_whole_answer_without_headers():
    rng = random.Random(4)
    text = bpm.compose_perception("Move it.", "a red triangle sits centered", rng, 0.0, 2000)
    assert "red triangle" in text


def test_detect_text_variant_reads_the_manifest(tmp_path):
    (tmp_path / "manifest-000.json").write_text('{"variant": "perception"}', encoding="utf-8")
    assert bpm.detect_text_variant(str(tmp_path)) == "perception"


def test_detect_text_variant_refuses_to_guess_without_a_manifest(tmp_path):
    with pytest.raises(ValueError, match="refusing to guess"):
        bpm.detect_text_variant(str(tmp_path))


def test_detect_text_variant_refuses_mixed_variants(tmp_path):
    (tmp_path / "manifest-000.json").write_text('{"variant": "perception"}', encoding="utf-8")
    (tmp_path / "manifest-001.json").write_text('{"variant": "endstate"}', encoding="utf-8")
    with pytest.raises(ValueError, match="mixes prompt variants"):
        bpm.detect_text_variant(str(tmp_path))


def test_compose_perception_puts_the_first_label_on_its_own_line():
    """token_budget_check's header matcher is line-anchored.

    An inline "... The first frame shows SCENE: ..." made it report scene presence 0 on a
    composed CSV where every row had one, which would mis-attribute the lost section if the
    umT5 budget were ever exceeded.
    """
    rng = random.Random(7)
    text = bpm.compose_perception("Move the object.", PERCEPTION_ANSWER, rng, 0.0, 2000)
    scene_line = next(ln for ln in text.split("\n") if "SCENE:" in ln)
    assert scene_line.lstrip().startswith("SCENE:")


# --- exact token cap ------------------------------------------------------------------
# The character proxy assumes >=3.3 chars/token. Measured across all 100 families on real
# composed prompts, the densest are G-163 at 2.88 and G-27 at 2.98, so a prompt sitting on
# the 1584-char cap can reach 550 tokens -- 38 over budget, truncated SILENTLY by umT5.


def _fake_counter(chars_per_token: float):
    """A tokenizer stand-in with a controllable density."""
    return lambda t: int(len(t) / chars_per_token) + 1


def test_token_cap_binds_when_the_char_proxy_would_not():
    """At 2.88 chars/token the char cap lets a prompt through at ~550 tokens."""
    rng = random.Random(11)
    # Many SHORT blocks so the char path's section-boundary trim lands right at the 1584
    # cap (1576 chars) rather than well under it; at 2.88 chars/token that is 548 tokens.
    # This is the real-world shape: G-27's composed prompts are dense and near the cap.
    body = "\n".join(f"S{i}: " + ("x " * 10) for i in range(60))
    count = _fake_counter(2.88)
    # char path alone: allowed up to max_chars, which at this density is over budget
    loose = bpm.compose_perception("Task.", body, random.Random(11), 0.0, 1584)
    assert count(loose) > 512
    # exact path: never over
    tight = bpm.compose_perception(
        "Task.", body, rng, 0.0, 1584, count_tokens=count, max_tokens=512
    )
    assert count(tight) <= 512


def test_token_cap_does_not_over_trim_sparse_text():
    """A long-but-sparse family must keep its content; a blanket lower char cap would not."""
    rng = random.Random(12)
    body = "\n".join(f"SECTION{i}: " + ("word " * 60) for i in range(4))
    count = _fake_counter(5.0)  # sparse
    text = bpm.compose_perception("Task.", body, rng, 0.0, 1584, count_tokens=count, max_tokens=512)
    assert "SECTION3:" in text, "sparse text was trimmed despite fitting the token budget"


def test_fit_to_token_budget_drops_whole_blocks_before_cutting_one():
    blocks = ["AAA: " + "a " * 50, "BBB: " + "b " * 50, "CCC: " + "c " * 50]
    count = _fake_counter(4.0)
    out = bpm.fit_to_token_budget("HEAD ", blocks, count, 40)
    assert count(out) <= 40
    assert out.startswith("HEAD")


def test_fit_to_token_budget_returns_head_when_nothing_fits():
    count = _fake_counter(4.0)
    out = bpm.fit_to_token_budget("HEAD ", ["x " * 200], count, 5)
    assert out == "HEAD"


def test_load_token_counter_returns_none_without_a_dir():
    assert bpm.load_token_counter("") is None
