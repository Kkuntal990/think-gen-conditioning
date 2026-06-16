"""Prepare the VBVR dataset for DiffSynth-Studio WAN training.

Reads a local copy of the VBVR dataset (HF: ``Video-Reason/VBVR-Dataset``) and
writes a DiffSynth ``metadata.csv`` mapping each sample's conditioning image
(first frame) and ground-truth video to the columns DiffSynth's
``UnifiedDataset`` expects (see :mod:`think_gen.data`).

Intended to run on the helper pod, where the dataset lives on the PVC:

    python scripts/data/prepare_vbvr.py \\
        --vbvr-root /outputs/vbvr \\
        --parquet /outputs/vbvr/train.parquet \\
        --out /outputs/vbvr/Wan2.2-TI2V-5B \\
        --mode ti2v --limit 256

VALIDATION TODOs — do these against the real dataset before the baseline run:

1. **Materialise media.** VBVR parquet rows reference files inside tar archives
   (``tar_file`` + ``*_path``). The .mp4/.png must be extracted onto the PVC so
   DiffSynth can read them by path. This script assumes the files already exist
   under ``--vbvr-root`` at the relative ``*_path`` locations; wire in the tar
   extraction (or ``datasets`` streaming) once the physical layout is confirmed.
2. **Confirm DiffSynth columns.** Verify ``metadata.csv`` column names and
   ``--data_file_keys`` against the official example dataset (see
   :mod:`think_gen.data`). They are parameterised, so any change is one line.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from think_gen.data import (
    VBVR_FIRST_FRAME,
    VBVR_PROMPT,
    VBVR_VIDEO,
    DiffSynthLayout,
    vbvr_to_metadata_row,
    write_metadata_csv,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_FIELDS = (VBVR_PROMPT, VBVR_VIDEO, VBVR_FIRST_FRAME)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vbvr-root",
        type=Path,
        required=True,
        help="VBVR root that the metadata file's *_path fields are relative to "
        "(also passed to DiffSynth as --dataset_base_path).",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        required=True,
        help="VBVR parquet (or jsonl) file holding the sample rows.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output dir for metadata.csv (e.g. /outputs/vbvr/Wan2.2-TI2V-5B).",
    )
    parser.add_argument("--mode", choices=("t2v", "ti2v"), default="ti2v")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max samples to write (0 = all). Use a small value for the smoke test.",
    )
    return parser.parse_args()


def load_rows(parquet_path: Path, limit: int) -> list[dict[str, object]]:
    """Load VBVR sample rows from a parquet/jsonl file.

    Args:
        parquet_path: path to the VBVR parquet (or ``.jsonl``) file.
        limit: max rows to load (``0`` = all).

    Returns:
        A list of sample dicts.
    """
    # Imported lazily so unit tests of think_gen.data need no heavy deps.
    import pandas as pd

    if parquet_path.suffix == ".jsonl":
        frame = pd.read_json(parquet_path, lines=True)
    else:
        frame = pd.read_parquet(parquet_path)
    if limit:
        frame = frame.head(limit)
    logger.info("Loaded %d VBVR rows from %s", len(frame), parquet_path)
    return frame.to_dict(orient="records")


def main() -> None:
    """Convert VBVR -> DiffSynth metadata.csv."""
    args = parse_args()
    layout = DiffSynthLayout(mode=args.mode)
    logger.info("Target layout: %s", layout.to_dict())

    samples = load_rows(args.parquet, args.limit)

    rows: list[dict[str, str]] = []
    skipped = 0
    needed = REQUIRED_FIELDS if args.mode == "ti2v" else (VBVR_PROMPT, VBVR_VIDEO)
    for sample in samples:
        if any(sample.get(field) in (None, "") for field in needed):
            skipped += 1
            continue
        rows.append(vbvr_to_metadata_row(sample, layout))

    out_csv = args.out / "metadata.csv"
    written = write_metadata_csv(rows, layout, out_csv)
    logger.info(
        "Done: %d rows written, %d skipped. dataset_base_path=%s --data_file_keys %s",
        written,
        skipped,
        args.vbvr_root,
        layout.data_file_keys,
    )


if __name__ == "__main__":
    main()
