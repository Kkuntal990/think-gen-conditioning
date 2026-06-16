"""Convert the VBVR dataset into the layout DiffSynth-Studio expects for WAN.

DiffSynth-Studio's ``UnifiedDataset`` reads a ``metadata.csv`` with a text
``prompt`` column plus file-path columns. The official Wan recipes — and the
bundled example datasets for **both** Wan2.2-TI2V-5B and Wan2.2-I2V-A14B — use a
plain ``video,prompt`` metadata and supply image conditioning via the *training*
flag ``--extra_inputs input_image``: for image-to-video training DiffSynth
derives the conditioning ``input_image`` from the **first frame of the target
video**, so no separate image column is needed. Paths are resolved relative to
``--dataset_base_path``.

We therefore emit ``video,prompt`` where ``video`` is VBVR's ground-truth clip
(whose first frame is VBVR's ``first_frame``). VBVR's standalone first-frame
image is only needed at *eval* time, where generation starts from VBVR-Bench's
``first_frame.png`` + ``prompt.txt``.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Field names in VBVR's data/metadata.parquet (HF: Video-Reason/VBVR-Dataset).
VBVR_PROMPT = "prompt"
VBVR_VIDEO = "ground_truth_video_path"
VBVR_FIRST_FRAME = "first_frame_path"
VBVR_GENERATOR = "generator"


@dataclass
class DiffSynthLayout:
    """Column layout for a DiffSynth-Studio ``metadata.csv``.

    Both text-to-video and image-conditioned (TI2V/I2V) training use the same
    ``video,prompt`` columns; image conditioning for TI2V/I2V is supplied at
    train time via ``--extra_inputs input_image`` (DiffSynth uses the video's
    first frame), not via a metadata column.

    Attributes:
        prompt_col: name of the text-prompt column.
        video_col: name of the target-video path column.
    """

    prompt_col: str = "prompt"
    video_col: str = "video"

    @property
    def columns(self) -> list[str]:
        """CSV header column order."""
        return [self.video_col, self.prompt_col]

    @property
    def data_file_keys(self) -> str:
        """The value to pass to DiffSynth's ``--data_file_keys`` flag."""
        return self.video_col

    def to_dict(self) -> dict[str, str]:
        """Serialise the layout for logging / manifests."""
        return {"columns": ",".join(self.columns), "data_file_keys": self.data_file_keys}


def vbvr_to_metadata_row(sample: dict[str, Any], layout: DiffSynthLayout) -> dict[str, str]:
    """Map one VBVR sample (a ``metadata.parquet`` row) to a DiffSynth row.

    The ``video`` path is kept relative (as stored in VBVR, i.e. relative to the
    tar-extraction root); DiffSynth resolves it against ``--dataset_base_path``.

    Args:
        sample: a VBVR record carrying at least the prompt and ground-truth
            video path.
        layout: the target column layout.

    Returns:
        A dict keyed by ``layout.columns``, ready for ``csv.DictWriter``.

    Raises:
        KeyError: if a required VBVR field is missing from ``sample``.
    """
    return {
        layout.video_col: str(sample[VBVR_VIDEO]),
        layout.prompt_col: str(sample[VBVR_PROMPT]),
    }


def write_metadata_csv(rows: list[dict[str, str]], layout: DiffSynthLayout, out_path: Path) -> int:
    """Write ``metadata.csv`` with the layout's header order.

    Args:
        rows: metadata rows from :func:`vbvr_to_metadata_row`.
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
