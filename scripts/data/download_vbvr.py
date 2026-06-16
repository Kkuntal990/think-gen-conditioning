"""Download a subset of the VBVR dataset from HF and extract it onto the PVC.

VBVR (HF: ``Video-Reason/VBVR-Dataset``) ships ``data/metadata.parquet`` plus
one tar per generator under ``tars/<generator>.tar``. Each tar extracts to
``<generator>/<task>/<sample>/...`` matching the parquet's ``*_path`` fields.
This script fetches the parquet + chosen generator tars and extracts them into
``--base-path`` (the DiffSynth ``--dataset_base_path``).

    python scripts/data/download_vbvr.py \\
        --base-path /outputs/vbvr \\
        --generators G-1_object_trajectory_data-generator,G-3_stable_sort_data-generator
    # or: --num-generators 3   (first N tars, by repo listing order)
"""

from __future__ import annotations

import argparse
import logging
import tarfile
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REPO = "Video-Reason/VBVR-Dataset"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-path", type=Path, required=True, help="Extraction root (PVC).")
    parser.add_argument("--repo", type=str, default=REPO, help="HF dataset repo id.")
    parser.add_argument(
        "--generators", type=str, default="", help="Comma-separated generator names (tar stems)."
    )
    parser.add_argument(
        "--num-generators",
        type=int,
        default=0,
        help="If --generators is empty, take the first N generator tars from the repo listing.",
    )
    parser.add_argument(
        "--skip-parquet", action="store_true", help="Don't re-download the parquet."
    )
    return parser.parse_args()


def main() -> None:
    """Download VBVR parquet + selected generator tars and extract them."""
    from huggingface_hub import hf_hub_download, list_repo_files

    args = parse_args()
    args.base_path.mkdir(parents=True, exist_ok=True)

    files = list_repo_files(args.repo, repo_type="dataset")
    tar_files = [f for f in files if f.startswith("tars/") and f.endswith(".tar")]

    if args.generators:
        wanted = {g.strip() for g in args.generators.split(",") if g.strip()}
        selected = [f for f in tar_files if Path(f).stem in wanted]
        missing = wanted - {Path(f).stem for f in selected}
        if missing:
            logger.warning("Generators not found in repo: %s", sorted(missing))
    elif args.num_generators:
        selected = tar_files[: args.num_generators]
    else:
        raise SystemExit("Pass --generators or --num-generators.")
    logger.info("Selected %d / %d generator tars", len(selected), len(tar_files))

    if not args.skip_parquet:
        p = hf_hub_download(
            args.repo, "data/metadata.parquet", repo_type="dataset", local_dir=str(args.base_path)
        )
        logger.info("metadata.parquet -> %s", p)

    for tar_rel in selected:
        local = hf_hub_download(
            args.repo, tar_rel, repo_type="dataset", local_dir=str(args.base_path)
        )
        logger.info("Extracting %s ...", tar_rel)
        with tarfile.open(local) as tf:
            tf.extractall(args.base_path)  # noqa: S202 (trusted dataset)
        Path(local).unlink(missing_ok=True)  # drop the tar after extraction to save space
    logger.info(
        "Done. Extracted %d generators under %s. Next: prepare_vbvr.py --base-path %s",
        len(selected),
        args.base_path,
        args.base_path,
    )


if __name__ == "__main__":
    main()
