"""Build the conditioned-SFT metadata: baseline (video, prompt) + a vlm_feature column.

Reads the baseline training ``metadata.csv`` (columns ``video, prompt``) and, for
each clip, computes its feature-cache path with the SAME rule the extractor used
(:func:`think_gen.conditioning.cache_path_for`). Clips whose cache exists get a
``vlm_feature`` value = the cache path RELATIVE to ``--vlm_base`` (the dataset
operator in ``train_vlm_cond.py`` resolves it against that base). Clips with no
cache are dropped (and counted), so the conditioned run trains only on covered
clips — coverage is logged so any gap vs the baseline's 100k is explicit.

``vlm_feature`` is relative to ``--vlm_base`` (cephfs ``/outputs/vbvr``), NOT to
the training ``--dataset_base_path`` (which for the real run is node-local
``/localdata/vbvr`` holding only the videos — the ~12.7 TB v2 cache set stays on
cephfs and is read from there).

Run on the helper pod (needs the PVC mounted to stat the caches):
    PYTHONPATH=/outputs/think-gen-vlmcond-src/src python build_vlm_metadata.py \\
        --base_metadata /outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv \\
        --cache_root /outputs/vbvr/vlm_cache/qwen3vl8b-planning-100k \\
        --vlm_base /outputs/vbvr \\
        --out /outputs/vbvr/Wan2.2-TI2V-5B/metadata_vlm.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

from think_gen.conditioning import cache_path_for

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_metadata", default="/outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv")
    p.add_argument("--cache_root", default="/outputs/vbvr/vlm_cache/qwen3vl8b-planning-100k")
    p.add_argument(
        "--vlm_base",
        default="/outputs/vbvr",
        help="vlm_feature is written relative to this (where caches live).",
    )
    p.add_argument("--out", default="/outputs/vbvr/Wan2.2-TI2V-5B/metadata_vlm.csv")
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap kept rows (0 = all). Use a small N for a smoke run.",
    )
    p.add_argument(
        "--allow_missing",
        action="store_true",
        help="Keep rows even if the cache is absent (NOT recommended; for dry runs).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cache_root = Path(args.cache_root)
    vlm_base = Path(args.vlm_base)

    total = kept = missing = 0
    csv.field_size_limit(sys.maxsize)  # prompts can be long
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    with open(args.base_metadata, newline="") as fin, open(args.out, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        if "video" not in reader.fieldnames:
            raise SystemExit(f"{args.base_metadata} has no 'video' column: {reader.fieldnames}")
        writer = csv.DictWriter(fout, fieldnames=["video", "prompt", "vlm_feature"])
        writer.writeheader()
        for row in reader:
            total += 1
            video = row["video"]
            cache_abs = cache_path_for(cache_root, video)
            if not args.allow_missing and not cache_abs.exists():
                missing += 1
                continue
            kept += 1
            writer.writerow(
                {
                    "video": video,
                    "prompt": row.get("prompt", ""),
                    "vlm_feature": os.path.relpath(cache_abs, vlm_base),
                }
            )
            if args.limit and kept >= args.limit:
                break

    pct = 100.0 * kept / total if total else 0.0
    logger.info(
        "base rows=%d  kept(with cache)=%d (%.1f%%)  missing=%d  ->  %s",
        total,
        kept,
        pct,
        missing,
        args.out,
    )
    if missing and not args.allow_missing:
        logger.warning(
            "%d clips lack a cache and were DROPPED — coverage vs the 100k "
            "baseline is %.1f%%. Re-run after extraction completes for full coverage.",
            missing,
            pct,
        )


if __name__ == "__main__":
    main()
