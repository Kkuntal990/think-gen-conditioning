"""Tests for the umT5 512-token budget gate.

Everything runs on the CHARACTER-ESTIMATE path (``--tokenizer ""``): no transformers, no
PVC, no network. That path is exactly reproducible (tokens = ceil(chars / 3.3)), so the
expected token counts, the truncation offsets and therefore the section attribution are all
computable by hand — which is what makes the section-boundary logic testable at all.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "tbc", Path("scripts/analysis/token_budget_check.py").resolve()
)
tbc = importlib.util.module_from_spec(spec)
# Register BEFORE exec: @dataclass resolves string annotations (PEP 563) by looking the
# defining module up in sys.modules, and crashes on None if it was never registered.
sys.modules[spec.name] = tbc
spec.loader.exec_module(tbc)

SECTIONS = list(tbc.PERCEPTION_SECTIONS)


def _count(text: str) -> int:
    """The offline counter under test."""
    return tbc.estimate_tokens(text)


def _row(n_chars: int, row_id: str = "clip") -> tuple[str, str]:
    """A label-less row of an exact character length."""
    return (row_id, "x" * n_chars)


def _sectioned(scene: int, layout: int, symbols: int, inventory: int) -> str:
    """Build a four-section perception text with exact per-section body lengths.

    Emission order is SCENE -> LAYOUT -> SYMBOLS -> INVENTORY, matching PERCEPTION_USER
    and think_gen.conditioning._PERCEPTION_SECTION_NAMES: least-redundant-with-the-VAE-
    latent first, so umT5's silent 512-token cut eats the APPEARANCE section.
    """
    # Newline-separated: PERCEPTION_SYSTEM mandates each label "at the start of its own
    # line", and the header pattern is line-anchored. Same total length as the old
    # space-separated form, so the char offsets in the truncation tests are unchanged.
    return (
        f"SCENE: {'a' * scene}\n"
        f"LAYOUT: {'c' * layout}\n"
        f"SYMBOLS: {'d' * symbols}\n"
        f"INVENTORY: {'b' * inventory}"
    )


# --------------------------------------------------------------------------- #
# The character-estimate fallback
# --------------------------------------------------------------------------- #


def test_estimate_over_counts_by_construction() -> None:
    """3.3 chars/token is measured LOW, so the estimate must round UP."""
    assert tbc.estimate_tokens("") == 0
    assert tbc.estimate_tokens("x" * 33) == 10
    assert tbc.estimate_tokens("x" * 34) == 11  # ceil, never floor


def test_counter_falls_back_loudly_without_a_tokenizer() -> None:
    count, label, exact = tbc.make_token_counter("", require_exact=False)
    assert exact is False
    assert label == tbc.ESTIMATE_LABEL
    assert count("x" * 330) == 100


def test_require_exact_refuses_the_estimate() -> None:
    """A cluster gate must not silently score a 512-token budget on a proxy."""
    with pytest.raises(SystemExit) as exc:
        tbc.make_token_counter("/no/such/umt5", require_exact=True)
    assert "require-exact" in str(exc.value)


# --------------------------------------------------------------------------- #
# Distribution + overflow accounting
# --------------------------------------------------------------------------- #


def test_distribution_stats_match_hand_computed_values() -> None:
    lengths = [33, 330, 660, 990, 3300]  # -> 10, 100, 200, 300, 1000 tokens
    rows = [_row(n, f"c{i}") for i, n in enumerate(lengths)]
    rep = tbc.analyze(rows, _count, 512, SECTIONS, 1.0)
    assert rep.n_rows == 5
    assert (rep.token_min, rep.token_max) == (10, 1000)
    assert rep.token_p50 == 200  # nearest-rank on the sorted [10,100,200,300,1000]
    assert rep.token_p90 == 1000


def test_overflow_fraction_and_gate_verdict() -> None:
    budget = 512
    over = int(budget * tbc.CHARS_PER_TOKEN) + 100
    rows = [_row(100, "ok0"), _row(100, "ok1"), _row(100, "ok2"), _row(over, "big")]
    rep = tbc.analyze(rows, _count, budget, SECTIONS, max_overflow_frac=0.5)
    assert rep.n_overflow == 1
    assert rep.overflow_frac == 0.25
    assert rep.passed is True
    strict = tbc.analyze(rows, _count, budget, SECTIONS, max_overflow_frac=0.1)
    assert strict.passed is False


def test_empty_rows_are_excluded_not_counted_as_fitting() -> None:
    rows = [("a", ""), ("b", "   "), ("c", "x" * 100)]
    rep = tbc.analyze(rows, _count, 512, SECTIONS, 1.0)
    assert rep.n_empty == 2
    assert rep.n_rows == 1


# --------------------------------------------------------------------------- #
# Section detection + truncation attribution
# --------------------------------------------------------------------------- #


def test_find_sections_returns_schema_order_positions() -> None:
    text = _sectioned(10, 10, 10, 10)
    found = tbc.find_sections(text, SECTIONS)
    assert [n for n, _ in found] == SECTIONS
    assert [s for _, s in found] == sorted(s for _, s in found)


def test_prose_mention_of_a_label_is_not_a_boundary() -> None:
    """'the layout is tight' must not fabricate a LAYOUT section."""
    text = "SCENE: a board whose layout is tight and whose scene is plain."
    assert [n for n, _ in tbc.find_sections(text, SECTIONS)] == ["scene"]


def test_markdown_and_newline_headers_are_recognised() -> None:
    """Same spellings conditioning.py's parser accepts — they CANNOT drift: this module
    now delegates to ``perception_header_match`` instead of copying the pattern."""
    text = (
        "**SCENE**: two balls.\n"
        "Then, the LAYOUT: a 3x3 grid.\n"
        "SYMBOLS: none.\n"
        "**INVENTORY**: a red ball."
    )
    assert [n for n, _ in tbc.find_sections(text, SECTIONS)] == SECTIONS


def test_em_dash_prose_does_not_open_a_section() -> None:
    """Adversarial-review S5: a dash is no longer an accepted header separator, and a
    label must start its own line. Both copies of the rule move together now."""
    text = "SCENE: a board.\nLAYOUT: a 3x1 row - the tiles sit in a tidy layout - centred."
    assert [n for n, _ in tbc.find_sections(text, SECTIONS)] == ["scene", "layout"]


def test_truncation_char_index_is_the_longest_fitting_prefix() -> None:
    budget = 512
    text = "x" * 5000
    cut = tbc.truncation_char_index(text, _count, budget)
    assert _count(text[:cut]) <= budget < _count(text[: cut + 1])
    assert cut == math.floor(budget * tbc.CHARS_PER_TOKEN)  # 1689


def test_short_rows_report_no_truncation() -> None:
    text = _sectioned(10, 10, 10, 10)
    assert tbc.truncation_char_index(text, _count, 512) == len(text)


def test_truncation_is_attributed_to_the_section_it_lands_in() -> None:
    """Emission order SCENE/LAYOUT/SYMBOLS/INVENTORY; the 512-token cut is char 1689."""
    text = _sectioned(scene=400, layout=1200, symbols=400, inventory=400)
    rep = tbc.analyze([("clip", text)], _count, 512, SECTIONS, 1.0)
    assert rep.n_overflow == 1
    assert rep.truncation_section == {"symbols": 1}
    assert rep.sections_lost == {"scene": 0, "layout": 0, "symbols": 0, "inventory": 1}
    assert rep.worst_rows[0]["lost_sections"] == ["inventory"]


def test_ordering_sacrifices_inventory_and_keeps_the_symbol_table() -> None:
    """The whole point of the S3 reorder: on an over-long row the section that dies is
    INVENTORY (appearance — already carried by the first-frame VAE latent), never the
    symbol-table sections. Before the reorder this row lost SYMBOLS instead."""
    text = _sectioned(scene=200, layout=4000, symbols=200, inventory=200)
    rep = tbc.analyze([("clip", text)], _count, 512, SECTIONS, 1.0)
    assert rep.truncation_section == {"layout": 1}
    assert rep.sections_lost["scene"] == 0
    assert rep.sections_lost["inventory"] == 1


def test_cut_before_the_first_label_is_preamble() -> None:
    """With the composed video,prompt map the preamble is the original VBVR task text.

    NOTE the "\\n" join: the header pattern is line-anchored, so whatever composes the
    prompt map MUST put the description's first label on its own line. Gluing the task
    text and "SCENE:" onto one line hides every section from this report (and the row is
    then attributed <unlabelled>), which is why the separator is asserted here.
    """
    text = "y" * 3000 + "\n" + _sectioned(10, 10, 10, 10)
    rep = tbc.analyze([("clip", text)], _count, 512, SECTIONS, 1.0)
    assert rep.truncation_section == {tbc.PREAMBLE: 1}
    assert rep.sections_lost == dict.fromkeys(SECTIONS, 1)


def test_unlabelled_rows_are_flagged_as_such() -> None:
    """A schema drift (no labels at all) must be visible, not silently attributed."""
    rep = tbc.analyze([_row(5000)], _count, 512, SECTIONS, 1.0)
    assert rep.truncation_section == {tbc.UNLABELLED: 1}
    assert rep.section_presence == dict.fromkeys(SECTIONS, 0)


def test_lost_chars_are_reported() -> None:
    text = "x" * 5000
    rep = tbc.analyze([("clip", text)], _count, 512, SECTIONS, 1.0)
    cut = tbc.truncation_char_index(text, _count, 512)
    assert rep.lost_chars_max == 5000 - cut


# --------------------------------------------------------------------------- #
# I/O + the report dataclass
# --------------------------------------------------------------------------- #


def test_read_rows_csv_handles_embedded_newlines(tmp_path: Path) -> None:
    """~5% of VBVR prompts contain newlines, so a real CSV reader is mandatory."""
    path = tmp_path / "prompt_map.csv"
    path.write_text('video,prompt\n"a/b/0/ground_truth.mp4","line one\nline two"\n')
    rows, field = tbc.read_rows(path, "", "video")
    assert field == "prompt"
    assert rows == [("a/b/0/ground_truth.mp4", "line one\nline two")]


def test_read_rows_jsonl_prefers_the_generated_text(tmp_path: Path) -> None:
    """`prompt` in a plan JSONL is the ORIGINAL task; the measured text is `answer_text`."""
    path = tmp_path / "shard-000.jsonl"
    path.write_text(
        json.dumps({"video": "v0", "prompt": "TASK", "answer_text": "SCENE: two balls."}) + "\n"
    )
    rows, field = tbc.read_rows(path, "", "video")
    assert field == "answer_text"
    assert rows == [("v0", "SCENE: two balls.")]


def test_read_rows_skips_a_torn_last_line(tmp_path: Path) -> None:
    """Producers append+flush per batch, so a preempted pod leaves a partial line."""
    path = tmp_path / "shard-000.jsonl"
    path.write_text(json.dumps({"video": "v0", "answer_text": "ok"}) + '\n{"video": "v1", "ans')
    rows, _ = tbc.read_rows(path, "", "video")
    assert rows == [("v0", "ok")]


def test_read_rows_rejects_a_missing_explicit_field(tmp_path: Path) -> None:
    path = tmp_path / "shard-000.jsonl"
    path.write_text(json.dumps({"video": "v0", "answer_text": "ok"}) + "\n")
    with pytest.raises(SystemExit):
        tbc.read_rows(path, "nope", "video")


def test_report_to_dict_is_json_serialisable() -> None:
    rep = tbc.analyze([_row(100)], _count, 512, SECTIONS, 0.02)
    d = rep.to_dict()
    assert json.loads(json.dumps(d))["budget"] == 512
    assert d["passed"] is True


# --------------------------------------------------------------------------- #
# The gate itself: main() must exit NON-ZERO on overflow
# --------------------------------------------------------------------------- #


def _run_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, texts: list[str], frac: str) -> Path:
    """Run main() over a hand-built JSONL and return the report path."""
    src = tmp_path / "shard-000.jsonl"
    src.write_text(
        "\n".join(json.dumps({"video": f"v{i}", "answer_text": t}) for i, t in enumerate(texts))
    )
    out = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "token_budget_check.py",
            "--input",
            str(src),
            "--tokenizer",
            "",
            "--max-overflow-frac",
            frac,
            "--out",
            str(out),
        ],
    )
    tbc.main()
    return out


def test_main_exits_non_zero_when_overflow_exceeds_the_threshold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    long_text = _sectioned(scene=400, layout=1200, symbols=400, inventory=400)
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, tmp_path, [long_text, "SCENE: short."], frac="0.02")
    # SystemExit with a message -> non-zero exit status, and the message names the section.
    assert exc.value.code != 0
    assert "symbols" in str(exc.value)


def test_main_writes_the_report_before_failing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The JSON must survive the gate: a failing run is exactly when it is needed."""
    long_text = _sectioned(scene=400, layout=1200, symbols=400, inventory=400)
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, tmp_path, [long_text], frac="0.0")
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"] is False
    assert report["exact"] is False  # the estimate path must be recorded, not hidden
    assert report["truncation_section"] == {"symbols": 1}


def test_main_returns_cleanly_when_everything_fits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = _run_main(monkeypatch, tmp_path, ["SCENE: two balls. SYMBOLS: none."], frac="0.02")
    report = json.loads(out.read_text())
    assert report["passed"] is True
    assert report["n_overflow"] == 0
    assert report["section_presence"]["scene"] == 1
