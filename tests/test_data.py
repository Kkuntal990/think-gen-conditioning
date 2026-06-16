"""Tests for the VBVR -> DiffSynth metadata conversion."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from think_gen.data import (
    VBVR_PROMPT,
    VBVR_VIDEO,
    DiffSynthLayout,
    vbvr_to_metadata_row,
    write_metadata_csv,
)

SAMPLE = {
    VBVR_PROMPT: "Move the object up off-screen, then return to the center.",
    VBVR_VIDEO: "G-11_handle_object_reappearance/task/00000000/ground_truth.mp4",
    "first_frame_path": "G-11_handle_object_reappearance/task/00000000/first_frame.png",
}


def test_layout_columns_and_keys() -> None:
    layout = DiffSynthLayout()
    assert layout.columns == ["video", "prompt"]
    assert layout.data_file_keys == "video"


def test_row_is_video_prompt() -> None:
    row = vbvr_to_metadata_row(SAMPLE, DiffSynthLayout())
    assert row == {"video": SAMPLE[VBVR_VIDEO], "prompt": SAMPLE[VBVR_PROMPT]}


def test_missing_field_raises() -> None:
    with pytest.raises(KeyError):
        vbvr_to_metadata_row({VBVR_PROMPT: "x"}, DiffSynthLayout())


def test_custom_column_names() -> None:
    layout = DiffSynthLayout(prompt_col="caption", video_col="clip")
    assert layout.columns == ["clip", "caption"]
    assert layout.data_file_keys == "clip"


def test_write_metadata_csv_roundtrip(tmp_path: Path) -> None:
    layout = DiffSynthLayout()
    rows = [vbvr_to_metadata_row(SAMPLE, layout)]
    out = tmp_path / "Wan2.2-TI2V-5B" / "metadata.csv"

    n = write_metadata_csv(rows, layout, out)

    assert n == 1
    assert out.exists()
    with out.open(newline="") as handle:
        read_back = list(csv.DictReader(handle))
    assert list(read_back[0].keys()) == ["video", "prompt"]
    assert read_back[0]["video"] == SAMPLE[VBVR_VIDEO]
