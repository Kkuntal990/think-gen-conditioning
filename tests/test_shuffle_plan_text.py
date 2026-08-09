"""Tests for the within-family plan shuffle (the oracle arm's negative control)."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "shuffle_plan_text", Path(__file__).parent.parent / "scripts/data/shuffle_plan_text.py"
)
shuf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(shuf)


def _recs(fam: str, n: int) -> list[dict]:
    return [
        {"video": f"In-Domain_50/{fam}/{i:05d}/ground_truth.mp4", "answer_text": f"plan-{fam}-{i}"}
        for i in range(n)
    ]


def test_family_of_bench_and_train_layouts():
    assert shuf.family_of("In-Domain_50/G-131_x_data-generator/00000/ground_truth.mp4") == (
        "G-131_x_data-generator"
    )
    assert shuf.family_of("G-51_gen/task_name/sample_0001/ground_truth.mp4") == "task_name"


def test_derange_never_fixes_a_point():
    rng = random.Random(0)
    for n in range(2, 12):
        items = list(range(n))
        out = shuf.derange(items, rng)
        assert sorted(out) == items  # a permutation
        assert all(a != b for a, b in zip(items, out))  # with no fixed point


def test_derange_rejects_singleton():
    with pytest.raises(ValueError):
        shuf.derange([1], random.Random(0))


def test_no_clip_keeps_its_own_plan():
    recs = _recs("famA", 5) + _recs("famB", 5)
    out, n, singles = shuf.shuffle_within_family(recs, seed=1)
    assert n == 10 and singles == []
    for r in out:
        assert r["shuffled_from"] != r["video"]


def test_plans_stay_inside_their_own_family():
    """A cross-family swap would change the SCENE KIND and weaken the control."""
    recs = _recs("famA", 4) + _recs("famB", 4)
    out, _, _ = shuf.shuffle_within_family(recs, seed=2)
    for r in out:
        assert shuf.family_of(r["video"]) == shuf.family_of(r["shuffled_from"])


def test_the_multiset_of_plans_is_preserved():
    recs = _recs("famA", 5)
    out, _, _ = shuf.shuffle_within_family(recs, seed=3)
    assert sorted(r["answer_text"] for r in out) == sorted(r["answer_text"] for r in recs)
    assert sorted(r["video"] for r in out) == sorted(r["video"] for r in recs)


def test_singleton_family_is_reported_not_silently_kept():
    recs = _recs("famA", 4) + _recs("solo", 1)
    out, n, singles = shuf.shuffle_within_family(recs, seed=4)
    assert singles == ["solo"] and n == 4
    solo = [r for r in out if shuf.family_of(r["video"]) == "solo"][0]
    assert "shuffled_from" not in solo  # untouched, and flagged to the caller


def test_deterministic_for_a_given_seed():
    recs = _recs("famA", 6)
    a, _, _ = shuf.shuffle_within_family(recs, seed=7)
    b, _, _ = shuf.shuffle_within_family(recs, seed=7)
    assert [r["shuffled_from"] for r in a] == [r["shuffled_from"] for r in b]


def test_end_to_end_writes_jsonl(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "shard-000.jsonl").write_text("\n".join(json.dumps(r) for r in _recs("famA", 5)) + "\n")
    out = tmp_path / "out"
    import sys

    argv = sys.argv
    sys.argv = ["x", "--text-dir", str(src), "--out", str(out), "--seed", "0"]
    try:
        shuf.main()
    finally:
        sys.argv = argv
    lines = (out / "shard-000.jsonl").read_text().strip().split("\n")
    assert len(lines) == 5
    for line in lines:
        r = json.loads(line)
        assert r["shuffled_from"] != r["video"]
