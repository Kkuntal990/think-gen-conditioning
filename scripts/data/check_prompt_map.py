#!/usr/bin/env python
"""Assert a prompt-map CSV actually carries a plan for (almost) every clip.

Why this exists. The oracle-plan ceiling answers "if the plan were PERFECT, does the DiT
score better?" A clip whose row came through the composition UNCHANGED carries no plan at
all, so it is scored as a plain baseline sample and drags the measured ceiling DOWN. A
handful of those is tolerable noise; a systematic gap (a failed extraction shard, a schema
mismatch that made ``section()`` return empty, a stale text dir) would silently turn the
ceiling into a near-replica of the baseline and invite exactly the wrong conclusion —
"a perfect plan does not help" — from what is really a plumbing bug.

So the gate fails loudly BEFORE the expensive generation run rather than after it.

Usage:
    python check_prompt_map.py --source bench_metadata.csv --map prompt_map_oracle.csv \\
        [--max-unplanned-frac 0.02]
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CSV_VIDEO = "video"
CSV_PROMPT = "prompt"


def read_pairs(path: Path) -> dict[str, str]:
    """Read a ``video,prompt`` CSV into a dict.

    A real CSV reader is mandatory: ~5% of VBVR prompts contain embedded newlines, so
    line-oriented tools (``cut``, ``wc -l``) miscount these files.

    Args:
        path: CSV path.

    Returns:
        Mapping ``video -> prompt``.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        return {r[CSV_VIDEO]: (r[CSV_PROMPT] or "") for r in csv.DictReader(fh)}


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="original video,prompt CSV")
    p.add_argument("--map", required=True, type=Path, help="composed prompt-map CSV")
    p.add_argument(
        "--max-unplanned-frac",
        type=float,
        default=0.02,
        help="fail if more than this fraction of rows carry no plan (default 2%%)",
    )
    return p.parse_args()


def main() -> None:
    """Compare a prompt map against its source and exit non-zero on poor coverage."""
    args = parse_args()
    src = read_pairs(args.source)
    dst = read_pairs(args.map)

    missing = sorted(set(src) - set(dst))
    unchanged = sorted(k for k, v in dst.items() if v.strip() == src.get(k, "").strip())
    grew = [len(dst[k]) - len(src[k]) for k in dst if k in src]
    grew.sort()

    logger.info("source rows=%d  map rows=%d", len(src), len(dst))
    logger.info("missing from map=%d  unchanged (no plan)=%d", len(missing), len(unchanged))
    if grew:
        logger.info(
            "prompt growth chars: p10=%d p50=%d p90=%d",
            grew[int(0.10 * (len(grew) - 1))],
            grew[int(0.50 * (len(grew) - 1))],
            grew[int(0.90 * (len(grew) - 1))],
        )
    for k in (missing + unchanged)[:10]:
        logger.warning("un-planned: %s", k)

    bad = len(missing) + len(unchanged)
    limit = args.max_unplanned_frac * max(1, len(src))
    if bad > limit:
        sys.exit(
            f"FAIL: {bad} of {len(src)} clips carry no plan "
            f"(limit {limit:.0f}). Do NOT trust a ceiling measured from this map."
        )
    logger.info("OK: oracle coverage complete (%d un-planned, limit %.0f)", bad, limit)


if __name__ == "__main__":
    main()
