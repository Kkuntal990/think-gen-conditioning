"""Convert the VBVR dataset into the on-disk layout DiffSynth-Studio expects.

DiffSynth-Studio's ``UnifiedDataset`` reads a ``metadata.csv`` whose rows map a
text ``prompt`` plus one or more *file-path* columns (the columns named by the
``--data_file_keys`` training flag) to model inputs. Paths in the CSV are
resolved relative to ``--dataset_base_path``.

For WAN training we use two layouts:

* **T2V** (Wan2.1-T2V-1.3B): columns ``video,prompt``; ``--data_file_keys video``.
* **TI2V / I2V** (Wan2.2-TI2V-5B, launched with ``--extra_inputs input_image``):
  columns ``input_image,video,prompt``; ``--data_file_keys "input_image,video"``.
  The conditioning ``input_image`` is VBVR's first frame and ``video`` is the
  ground-truth clip — a clean match for image+text -> video training.

NOTE: the exact DiffSynth column names / ``--data_file_keys`` value should be
confirmed once against the official example dataset
(``modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset
--include "wanvideo/Wan2.2-TI2V-5B/*"`` then read its ``metadata.csv``). They
are parameterised on :class:`DiffSynthLayout` so any mismatch is a one-line fix.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Field names in a VBVR sample (HF dataset: Video-Reason/VBVR-Dataset).
VBVR_PROMPT = "prompt"
VBVR_FIRST_FRAME = "first_frame_path"
VBVR_FINAL_FRAME = "final_frame_path"
VBVR_VIDEO = "ground_truth_video_path"


@dataclass
class DiffSynthLayout:
    """Column layout for a DiffSynth-Studio ``metadata.csv``.

    Attributes:
        mode: ``"t2v"`` (text -> video) or ``"ti2v"`` (image + text -> video).
        prompt_col: name of the text-prompt column.
        video_col: name of the ground-truth video path column.
        image_col: name of the conditioning-image path column (``ti2v`` only).
    """

    mode: str = "ti2v"
    prompt_col: str = "prompt"
    video_col: str = "video"
    image_col: str = "input_image"

    def __post_init__(self) -> None:
        if self.mode not in ("t2v", "ti2v"):
            raise ValueError(f"mode must be 't2v' or 'ti2v', got {self.mode!r}")

    @property
    def columns(self) -> list[str]:
        """CSV header column order."""
        if self.mode == "ti2v":
            return [self.image_col, self.video_col, self.prompt_col]
        return [self.video_col, self.prompt_col]

    @property
    def data_file_keys(self) -> str:
        """The value to pass to DiffSynth's ``--data_file_keys`` flag."""
        if self.mode == "ti2v":
            return f"{self.image_col},{self.video_col}"
        return self.video_col

    def to_dict(self) -> dict[str, str]:
        """Serialise the layout for logging / manifests."""
        return {
            "mode": self.mode,
            "columns": ",".join(self.columns),
            "data_file_keys": self.data_file_keys,
        }


def vbvr_to_metadata_row(sample: dict[str, Any], layout: DiffSynthLayout) -> dict[str, str]:
    """Map one VBVR sample to a DiffSynth ``metadata.csv`` row.

    File paths are kept relative (as stored in VBVR); DiffSynth resolves them
    against ``--dataset_base_path``, so point that flag at the VBVR root.

    Args:
        sample: a VBVR record carrying at least the prompt and ground-truth
            video path, plus the first-frame path when ``layout.mode == "ti2v"``.
        layout: the target column layout.

    Returns:
        A dict keyed by ``layout.columns``, ready for ``csv.DictWriter``.

    Raises:
        KeyError: if a required VBVR field is missing from ``sample``.
    """
    row: dict[str, str] = {
        layout.prompt_col: str(sample[VBVR_PROMPT]),
        layout.video_col: str(sample[VBVR_VIDEO]),
    }
    if layout.mode == "ti2v":
        row[layout.image_col] = str(sample[VBVR_FIRST_FRAME])
    return row


def write_metadata_csv(rows: list[dict[str, str]], layout: DiffSynthLayout, out_path: Path) -> int:
    """Write ``metadata.csv`` with the layout's header order.

    Args:
        rows: metadata rows as produced by :func:`vbvr_to_metadata_row`.
        layout: layout whose ``columns`` define the header order.
        out_path: destination ``metadata.csv`` path (parents are created).

    Returns:
        The number of rows written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=layout.columns)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d rows to %s (columns=%s)", len(rows), out_path, layout.columns)
    return len(rows)
