"""Tests for the re-score verification gate (crash recovery vs. silent metric drift)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "verify_rescore", Path(__file__).parent.parent / "scripts/eval/verify_rescore.py"
)
vr = importlib.util.module_from_spec(_SPEC)
# Register before exec: @dataclass resolves string annotations (PEP 563) by looking the
# defining module up in sys.modules, and crashes on None if it was never registered.
sys.modules[_SPEC.name] = vr
_SPEC.loader.exec_module(vr)


def _run(tmp: Path, name: str, scores: dict[str, float]) -> Path:
    """Write a minimal EvalKit-shaped results JSON and return its path."""
    samples = [{"video_path": f"/outputs/eval/{name}/{k}", "score": v} for k, v in scores.items()]
    path = tmp / f"{name}_vbvr_results.json"
    path.write_text(json.dumps({"model_name": name, "samples": samples, "summary": {}}))
    return path


def test_sample_key_is_independent_of_run_root() -> None:
    a = vr.sample_key({"video_path": "/outputs/eval/run-a/In_Domain_50/G-24/x.mp4"})
    b = vr.sample_key({"video_path": "/somewhere/else/run-b/In_Domain_50/G-24/x.mp4"})
    assert a == b == "In_Domain_50/G-24/x.mp4"


def test_recovered_clips_are_counted() -> None:
    before = {"In_Domain_50/G-24/a.mp4": 0.0, "In_Domain_50/G-24/b.mp4": 0.0}
    after = {"In_Domain_50/G-24/a.mp4": 0.79, "In_Domain_50/G-24/b.mp4": 0.83}
    rep = vr.compare(before, after, tol=1e-9)
    assert len(rep.recovered) == 2
    assert rep.is_surgical


def test_identical_working_clips_are_surgical() -> None:
    scores = {"In_Domain_50/G-1/a.mp4": 0.8232593115372422}
    rep = vr.compare(dict(scores), dict(scores), tol=1e-9)
    assert rep.drifted == []
    assert rep.max_drift == 0.0
    assert rep.is_surgical


def test_drift_in_a_working_clip_fails_the_gate() -> None:
    """A working clip whose score moves means the fix redefined the metric, not the crash."""
    before = {"In_Domain_50/G-1/a.mp4": 0.80}
    after = {"In_Domain_50/G-1/a.mp4": 0.85}
    rep = vr.compare(before, after, tol=1e-9)
    assert len(rep.drifted) == 1
    assert not rep.is_surgical
    assert rep.max_drift == pytest.approx(0.05)


def test_drift_within_tolerance_is_ignored() -> None:
    before = {"In_Domain_50/G-1/a.mp4": 0.8000000000}
    after = {"In_Domain_50/G-1/a.mp4": 0.8000000001}
    rep = vr.compare(before, after, tol=1e-6)
    assert rep.drifted == []
    assert rep.is_surgical


def test_newly_zero_clip_is_a_regression() -> None:
    """The fix must never take a clip that worked and turn it into a crash."""
    rep = vr.compare({"In_Domain_50/G-1/a.mp4": 0.8}, {"In_Domain_50/G-1/a.mp4": 0.0}, tol=1e-9)
    assert len(rep.newly_zero) == 1
    assert not rep.is_surgical


def test_genuine_zeros_are_not_reported_as_recovered() -> None:
    rep = vr.compare({"In_Domain_50/G-9/a.mp4": 0.0}, {"In_Domain_50/G-9/a.mp4": 0.0}, tol=1e-9)
    assert rep.recovered == []
    assert rep.still_zero == ["In_Domain_50/G-9/a.mp4"]
    assert rep.is_surgical


def test_mean_uses_only_shared_clips() -> None:
    """A clip missing from one run must not silently shift the reported means."""
    before = {"a/b/x.mp4": 0.0, "a/b/y.mp4": 1.0, "a/b/only_before.mp4": 0.5}
    after = {"a/b/x.mp4": 0.5, "a/b/y.mp4": 1.0}
    rep = vr.compare(before, after, tol=1e-9)
    assert rep.mean_before == pytest.approx(0.5)
    assert rep.mean_after == pytest.approx(0.75)
    assert rep.to_dict()["mean_delta"] == pytest.approx(0.25)


def test_load_scores_round_trips(tmp_path: Path) -> None:
    path = _run(tmp_path, "oracle", {"In_Domain_50/G-24/a.mp4": 0.42})
    assert vr.load_scores(path) == {"In_Domain_50/G-24/a.mp4": 0.42}


def test_load_scores_skips_samples_without_a_score(tmp_path: Path) -> None:
    path = tmp_path / "r_vbvr_results.json"
    path.write_text(
        json.dumps(
            {
                "samples": [
                    {"video_path": "a/b/ok.mp4", "score": 0.3},
                    {"video_path": "a/b/missing.mp4"},
                ]
            }
        )
    )
    assert vr.load_scores(path) == {"a/b/ok.mp4": 0.3}


def test_family_of_extracts_the_task() -> None:
    assert vr.family_of("Out_of_Domain_50/O-34/clip.mp4") == "O-34"
    assert vr.family_of("bare") == "bare"


def test_to_dict_reports_the_recovery_counts() -> None:
    before = {"a/G-24/1.mp4": 0.0, "a/G-1/2.mp4": 0.6}
    after = {"a/G-24/1.mp4": 0.8, "a/G-1/2.mp4": 0.6}
    d = vr.compare(before, after, tol=1e-9).to_dict()
    assert d["n_recovered"] == 1
    assert d["n_drifted"] == 0
    assert d["is_surgical"] is True
    assert d["mean_delta"] == pytest.approx(0.4)
