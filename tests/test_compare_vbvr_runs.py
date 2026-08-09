"""Tests for the paired VBVR run comparison + the pre-registered decision rule."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "compare_vbvr_runs", Path(__file__).parent.parent / "scripts/eval/compare_vbvr_runs.py"
)
cmp_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cmp_mod)


def _run(tmp: Path, name: str, scores: dict[str, float]) -> Path:
    """Write a minimal EvalKit-shaped results JSON."""
    samples = [{"video_path": f"/outputs/eval/{name}/{k}", "score": v} for k, v in scores.items()]
    ids = [v for k, v in scores.items() if k.startswith("In-Domain")]
    ood = [v for k, v in scores.items() if k.startswith("Out-of-Domain")]
    allv = list(scores.values())
    doc = {
        "model_name": name,
        "samples": samples,
        "summary": {
            "In_Domain": {"mean_score": sum(ids) / len(ids), "num_samples": len(ids)},
            "Out_of_Domain": {"mean_score": sum(ood) / len(ood), "num_samples": len(ood)},
            "overall": {"mean_score": sum(allv) / len(allv), "num_samples": len(allv)},
        },
    }
    p = tmp / f"{name}.json"
    p.write_text(json.dumps(doc))
    return p


def test_sample_key_is_output_root_independent():
    a = {"video_path": "/outputs/eval/runA/In-Domain_50/G-1_task/00000.mp4"}
    b = {"video_path": "/other/place/runB/In-Domain_50/G-1_task/00000.mp4"}
    assert cmp_mod.sample_key(a) == cmp_mod.sample_key(b) == "In-Domain_50/G-1_task/00000.mp4"


def test_pairing_cancels_clip_difficulty_variance():
    # Wildly different per-clip difficulty, but a constant +0.10 arm effect.
    base = [0.01, 0.97, 0.30, 0.85, 0.02]
    deltas = [0.10] * len(base)
    st = cmp_mod.paired_stats(deltas)
    assert st["mean"] == pytest.approx(0.10)
    assert st["se"] == pytest.approx(0.0)  # zero variance in the DIFFERENCES


def test_paired_stats_matches_hand_computation():
    st = cmp_mod.paired_stats([0.0, 0.2, 0.4])
    assert st["n"] == 3
    assert st["mean"] == pytest.approx(0.2)
    assert st["sd"] == pytest.approx(0.2)
    assert st["se"] == pytest.approx(0.2 / 3**0.5)


def test_paired_stats_handles_empty_and_singleton():
    assert cmp_mod.paired_stats([])["n"] == 0
    assert cmp_mod.paired_stats([0.5])["mean"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "delta,expect",
    [
        (0.20, "PLAN MATTERS"),
        (0.05, "PLAN MATTERS"),
        (0.03, "WEAK"),
        (0.02, "NULL"),
        (0.0, "NULL"),
        (-0.1, "NULL"),
    ],
)
def test_decision_rule_boundaries(delta, expect):
    assert cmp_mod.verdict(delta).startswith(expect)


def test_split_of():
    assert cmp_mod.split_of("In-Domain_50/x/0.mp4") == "In_Domain"
    assert cmp_mod.split_of("Out-of-Domain_50/x/0.mp4") == "Out_of_Domain"


def test_load_run_round_trip(tmp_path):
    scores = {"In-Domain_50/t/00000.mp4": 0.5, "Out-of-Domain_50/t/00001.mp4": 0.25}
    per_clip, summary = cmp_mod.load_run(_run(tmp_path, "r", scores))
    assert per_clip == scores
    assert summary["overall"]["mean_score"] == pytest.approx(0.375)


def test_verdict_is_suppressed_unless_explicitly_requested(tmp_path, caplog):
    """The rule is oracle-specific; printing it on any other comparison misleads."""
    import sys

    b = _run(tmp_path, "b2", {"In-Domain_50/t/0.mp4": 0.4, "Out-of-Domain_50/t/1.mp4": 0.2})
    a = _run(tmp_path, "a2", {"In-Domain_50/t/0.mp4": 0.4, "Out-of-Domain_50/t/1.mp4": 0.2})
    argv = sys.argv
    sys.argv = ["x", "--baseline", str(b), "--arm", str(a)]
    try:
        with caplog.at_level("INFO"):
            cmp_mod.main()
    finally:
        sys.argv = argv
    assert "Overall paired delta" in caplog.text
    assert "VERDICT" not in caplog.text
    assert "NULL" not in caplog.text


def test_end_to_end_reports_and_excludes_unpaired(tmp_path, caplog):
    b = _run(
        tmp_path,
        "base",
        {
            "In-Domain_50/t/00000.mp4": 0.40,
            "Out-of-Domain_50/t/00001.mp4": 0.20,
            "In-Domain_50/t/00002.mp4": 0.60,
        },
    )
    a = _run(
        tmp_path,
        "arm",
        {
            "In-Domain_50/t/00000.mp4": 0.50,
            "Out-of-Domain_50/t/00001.mp4": 0.30,
            "In-Domain_50/t/00003.mp4": 0.99,  # only in arm -> must be excluded
        },
    )
    import sys

    argv = sys.argv
    sys.argv = ["x", "--baseline", str(b), "--arm", str(a), "--apply-decision-rule"]
    try:
        with caplog.at_level("INFO"):
            cmp_mod.main()
    finally:
        sys.argv = argv
    out = caplog.text
    assert "paired on 2 clips" in out
    assert "UNPAIRED CLIPS" in out
    assert "+0.1000" in out  # constant +0.10 on both paired clips
    assert "NULL" not in out  # +0.10 clears the rule
    assert "PLAN MATTERS" in out


def test_clustered_se_exceeds_iid_when_families_are_correlated() -> None:
    """5 clips/family share a generator; ignoring that understates the SE."""
    deltas, fams = [], []
    for f in range(20):
        base = 0.4 if f % 2 == 0 else -0.4  # strong between-family component
        for i in range(5):
            deltas.append(base + (0.01 * i))
            fams.append(f"F-{f}")
    st = cmp_mod.paired_stats(deltas, fams)
    assert st["n_clusters"] == 20
    assert st["se"] > st["se_iid"]
    assert st["inflation"] > 1.0
    assert st["icc"] > 0.5
    assert abs(st["t"]) < abs(st["t_iid"])


def test_no_family_correlation_leaves_se_close_to_iid() -> None:
    """With no between-family structure the clustered SE should not blow up."""
    deltas, fams = [], []
    for f in range(20):
        for i in range(5):
            deltas.append(0.1 if (f + i) % 2 else -0.1)
            fams.append(f"F-{f}")
    st = cmp_mod.paired_stats(deltas, fams)
    assert st["inflation"] < 1.2


def test_omitting_families_preserves_iid_behaviour() -> None:
    deltas = [0.1, 0.2, -0.05, 0.3]
    st = cmp_mod.paired_stats(deltas)
    assert st["se"] == st["se_iid"]
    assert st["n_clusters"] == 0
    assert st["inflation"] == 1.0


def test_single_family_falls_back_to_iid() -> None:
    st = cmp_mod.paired_stats([0.1, 0.2, 0.3], ["F-1", "F-1", "F-1"])
    assert st["se"] == st["se_iid"]


def test_mismatched_family_length_falls_back_to_iid() -> None:
    st = cmp_mod.paired_stats([0.1, 0.2, 0.3], ["F-1", "F-2"])
    assert st["se"] == st["se_iid"]


def test_family_of_extracts_task_component() -> None:
    assert cmp_mod.family_of("In-Domain_50/G-24_foo/00001.mp4") == "G-24_foo"
    assert cmp_mod.family_of("bare") == "bare"


def test_t_crit_shrinks_toward_1_96_with_df() -> None:
    assert cmp_mod._t_crit_95(1) > 12
    assert cmp_mod._t_crit_95(99) == pytest.approx(1.984, rel=1e-3)
    assert cmp_mod._t_crit_95(10_000) == pytest.approx(1.96)
    assert cmp_mod._t_crit_95(35) < cmp_mod._t_crit_95(25)
