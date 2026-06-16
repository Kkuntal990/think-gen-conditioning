"""Tests for the VBVR -> DiffSynth metadata conversion."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from think_gen.data import (
    VBVR_FIRST_FRAME,
    VBVR_PROMPT,
    VBVR_VIDEO,
    DiffSynthLayout,
    vbvr_to_metadata_row,
    write_metadata_csv,
)

SAMPLE = {
    VBVR_PROMPT: "Move the object up off-screen, then return to the center.",
    VBVR_FIRST_FRAME: "frames/0001_first.png",
    VBVR_VIDEO: "videos/0001.mp4",
}


def test_ti2v_layout_columns_and_keys() -> None:
    layout = DiffSynthLayout(mode="ti2v")
    assert layout.columns == ["input_image", "video", "prompt"]
    assert layout.data_file_keys == "input_image,video"


def test_t2v_layout_columns_and_keys() -> None:
    layout = DiffSynthLayout(mode="t2v")
    assert layout.columns == ["video", "prompt"]
    assert layout.data_file_keys == "video"


def test_invalid_mode_raises() -> None:
    with pytest.raises(ValueError):
        DiffSynthLayout(mode="i2i")


def test_ti2v_row_has_image_video_prompt() -> None:
    row = vbvr_to_metadata_row(SAMPLE, DiffSynthLayout(mode="ti2v"))
    assert row == {
        "input_image": "frames/0001_first.png",
        "video": "videos/0001.mp4",
        "prompt": SAMPLE[VBVR_PROMPT],
    }


def test_t2v_row_omits_image() -> None:
    row = vbvr_to_metadata_row(SAMPLE, DiffSynthLayout(mode="t2v"))
    assert "input_image" not in row
    assert set(row) == {"video", "prompt"}


def test_missing_field_raises() -> None:
    with pytest.raises(KeyError):
        vbvr_to_metadata_row({VBVR_PROMPT: "x"}, DiffSynthLayout(mode="t2v"))


def test_write_metadata_csv_roundtrip(tmp_path: Path) -> None:
    layout = DiffSynthLayout(mode="ti2v")
    rows = [vbvr_to_metadata_row(SAMPLE, layout)]
    out = tmp_path / "Wan2.2-TI2V-5B" / "metadata.csv"

    n = write_metadata_csv(rows, layout, out)

    assert n == 1
    assert out.exists()
    with out.open(newline="") as handle:
        read_back = list(csv.DictReader(handle))
    assert list(read_back[0].keys()) == ["input_image", "video", "prompt"]
    assert read_back[0]["video"] == "videos/0001.mp4"
