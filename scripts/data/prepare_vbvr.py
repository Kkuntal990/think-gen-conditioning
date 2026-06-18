"""Build a DiffSynth-Studio ``metadata.csv`` from VBVR's ``metadata.parquet``.

Run after ``download_vbvr.py`` has fetched + extracted some generator tars onto
the PVC. Emits ``video,prompt`` rows (see :mod:`think_gen.data`) pointing at the
extracted ground-truth clips, with paths relative to ``--base-path`` (which is
also passed to DiffSynth as ``--dataset_base_path``).

    python scripts/data/prepare_vbvr.py \\
        --parquet /outputs/vbvr/metadata.parquet \\
        --base-path /outputs/vbvr \\
        --out /outputs/vbvr/Wan2.2-TI2V-5B \\
        --generators G-1_object_trajectory_data-generator,G-3_stable_sort_data-generator \\
        --limit 0 --require-exists
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from think_gen.data import (
    VBVR_GENERATOR,
    VBVR_PROMPT,
    VBVR_VIDEO,
    DiffSynthLayout,
    vbvr_to_metadata_row,
    write_metadata_csv,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True, help="VBVR metadata.parquet path.")
    parser.add_argument(
        "--base-path",
        type=Path,
        required=True,
        help="Root the *_path fields resolve against (tar extraction root; also "
        "DiffSynth --dataset_base_path).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output dir for metadata.csv.")
    parser.add_argument(
        "--generators",
        type=str,
        default="",
        help="Comma-separated generator names to include (default: all present on disk).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max total rows (0 = all matched).")
    parser.add_argument(
        "--per-generator-limit",
        type=int,
        default=0,
        help="Max rows PER generator (0 = no cap). Gives a balanced breadth-first subset "
        "across all generators present (e.g. 500 -> 500 clips/task).",
    )
    parser.add_argument(
        "--require-exists",
        action="store_true",
        help="Only keep rows whose ground-truth video file exists under --base-path.",
    )
    return parser.parse_args()


def main() -> None:
    """Convert VBVR metadata.parquet -> DiffSynth metadata.csv (video,prompt)."""
    import pandas as pd  # lazy: keep think_gen.data import-light for tests

    args = parse_args()
    layout = DiffSynthLayout()
    logger.info("Target layout: %s", layout.to_dict())

    frame = pd.read_parquet(args.parquet)
    logger.info("Loaded %d VBVR rows", len(frame))

    if args.generators:
        wanted = {g.strip() for g in args.generators.split(",") if g.strip()}
        frame = frame[frame[VBVR_GENERATOR].isin(wanted)]
        logger.info("Filtered to %d generators -> %d rows", len(wanted), len(frame))

    rows: list[dict[str, str]] = []
    skipped_missing = 0
    per_gen: dict[str, int] = {}
    for sample in frame.to_dict(orient="records"):
        if sample.get(VBVR_PROMPT) in (None, "") or sample.get(VBVR_VIDEO) in (None, ""):
            continue
        gen = str(sample.get(VBVR_GENERATOR, ""))
        if args.per_generator_limit and per_gen.get(gen, 0) >= args.per_generator_limit:
            continue
        if args.require_exists and not (args.base_path / str(sample[VBVR_VIDEO])).is_file():
            skipped_missing += 1
            continue
        rows.append(vbvr_to_metadata_row(sample, layout))
        per_gen[gen] = per_gen.get(gen, 0) + 1
        if args.limit and len(rows) >= args.limit:
            break
    logger.info(
        "Covered %d generators (per-generator-limit=%d)", len(per_gen), args.per_generator_limit
    )

    out_csv = args.out / "metadata.csv"
    written = write_metadata_csv(rows, layout, out_csv)
    logger.info(
        "Done: %d rows -> %s (%d skipped: video file missing under %s). "
        "Train with --dataset_base_path %s --dataset_metadata_path %s "
        "--data_file_keys %s --extra_inputs input_image",
        written,
        out_csv,
        skipped_missing,
        args.base_path,
        args.base_path,
        out_csv,
        layout.data_file_keys,
    )


if __name__ == "__main__":
    main()
