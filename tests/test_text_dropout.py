"""Tests for the _TextDropoutDataset wrapper (arm B of the S1 triage).

Regression guard for the crash that killed td50 at training start:
``AttributeError: '_TextDropoutDataset' object has no attribute 'load_from_cache'``
— DiffSynth's runner reads ``dataset.load_from_cache`` and the plain wrapper did
not forward it. The module's heavy deps (torch/accelerate/diffsynth) are imported
inside functions, so the class loads with stdlib only.
"""

from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import pytest

_MOD_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train" / "train_vlm_cond.py"
_spec = importlib.util.spec_from_file_location("train_vlm_cond_mod", _MOD_PATH)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod  # so pickle can resolve the class by module name
_spec.loader.exec_module(_mod)
TextDropoutDataset = _mod._TextDropoutDataset


class _FakeBase:
    """Minimal stand-in for DiffSynth's UnifiedDataset (module-level -> picklable)."""

    def __init__(self) -> None:
        self.load_from_cache = False  # the bool flag the runner reads
        self.data_file_keys = ["video"]
        self._items = [{"prompt": f"p{i}", "video": i} for i in range(5)]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int):
        return self._items[i]


def test_delegates_load_from_cache_and_other_attrs() -> None:
    # The exact crash: runner reads dataset.load_from_cache -> must pass through.
    ds = TextDropoutDataset(_FakeBase(), p=0.5)
    assert ds.load_from_cache is False
    assert ds.data_file_keys == ["video"]  # any other protocol attr delegates too
    assert len(ds) == 5


def test_missing_attr_still_raises_attributeerror() -> None:
    ds = TextDropoutDataset(_FakeBase(), p=0.0)
    with pytest.raises(AttributeError):
        _ = ds.definitely_not_a_real_attr


def test_dropout_p1_empties_p0_keeps_and_does_not_mutate_base() -> None:
    assert TextDropoutDataset(_FakeBase(), p=0.0)[0]["prompt"] == "p0"  # p=0 unchanged
    drop = TextDropoutDataset(_FakeBase(), p=1.0)[0]
    assert drop["prompt"] == "" and "prompt" in drop  # emptied, not deleted
    base = _FakeBase()
    _ = TextDropoutDataset(base, p=1.0)[0]
    assert base[0]["prompt"] == "p0"  # base item untouched (copy-on-edit)


def test_picklable_for_spawn_workers() -> None:
    # clean-resume runs the DataLoader with spawn, which pickles the dataset.
    rt = pickle.loads(pickle.dumps(TextDropoutDataset(_FakeBase(), p=0.5)))
    assert rt.p == 0.5
    assert rt.load_from_cache is False  # __getattr__ still resolves after unpickle
    assert len(rt) == 5
