#!/usr/bin/env python
"""Find corrupt/truncated ``.pt`` caches without reading them in full.

Why this exists. A node died mid-encode and its pods had to be force-deleted; on cephfs a
``tmp -> rename`` can complete before the data flushes, so a cache can land at its final name
while truncated. ``torch.load`` then dies with ``KeyError: "filename 'storages' not found"`` —
it fails to see a zip archive and falls back to the legacy tar reader. The count check we ran
after extraction (99,958 files == 99,958 manifest rows) cannot catch this: **file count and
file integrity are different properties**.

Two stages, cheapest first. A truncated write is SHORT, so ``stat`` alone clears the vast
majority: only files below the smallest plausible full cache get opened, and then just their zip
central directory is read. A first attempt opened every archive and called ``testzip()``, which
CRC-checks every member — that reads all ~15TB and measured ~0.5 files/s (15h+). Paths come from
the phase-1 manifest rather than a tree walk, because enumerating ~100k files on cephfs is itself
slower than the check.

Usage:
    python check_cache_integrity.py --cache-root <root> --shard-index 0 --num-shards 4 \\
        --out /outputs/analysis/cache_integrity/shard-0.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import zipfile
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def is_intact(path: Path) -> tuple[bool, str]:
    """Cheap completeness test for a torch-saved ``.pt``.

    Args:
        path: Cache file.

    Returns:
        ``(ok, reason)``. ``ok`` is False for a missing file, a non-zip (which is what a
        truncated write looks like), a corrupt central directory, or an archive with no
        ``data.pkl`` member.
    """
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return False, "missing"
    # Open EVERY file. A size prefilter is UNSOUND here: a partially flushed 164MB write can
    # land at e.g. 150MB — above any sane threshold — and still be missing its central
    # directory, so "big enough" does not imply "readable". A first version trusted size and
    # produced false negatives that only surfaced as a training crash.
    # This is still cheap: constructing a ZipFile seeks to the end-of-central-directory record
    # and reads the directory (a few KB), unlike testzip(), which CRCs every member and drags
    # the whole ~15TB off cephfs.
    try:
        with zipfile.ZipFile(path) as z:
            if not any(n.endswith("data.pkl") for n in z.namelist()):
                return False, f"{size}B: no data.pkl"
    except zipfile.BadZipFile as exc:
        return False, f"{size}B: BadZipFile: {exc}"
    except Exception as exc:  # noqa: BLE001 - any read failure means unusable
        return False, f"{size}B: {type(exc).__name__}: {exc}"
    return True, "ok"


def main() -> None:
    """Check this shard's slice and write the bad paths."""
    from think_gen.conditioning import cache_path_for

    args = parse_args()
    videos: list[str] = []
    for jf in sorted((args.cache_root / "_gen").glob("*.jsonl")):
        with jf.open() as fh:
            for line in fh:
                try:
                    videos.append(json.loads(line)["video"])
                except Exception:  # noqa: BLE001
                    continue
    videos = sorted(set(videos))
    mine = videos[args.shard_index :: args.num_shards]
    logger.info("shard %d/%d: %d caches to check", args.shard_index, args.num_shards, len(mine))

    bad, t0 = [], time.time()
    for i, v in enumerate(mine):
        ok, reason = is_intact(cache_path_for(args.cache_root, v))
        if not ok:
            bad.append((v, reason))
            logger.warning("CORRUPT %s (%s)", v, reason)
        if (i + 1) % 2000 == 0:
            rate = (i + 1) / (time.time() - t0)
            logger.info(
                "[%d/%d] bad=%d %.0f/s ETA %.1f min",
                i + 1,
                len(mine),
                len(bad),
                rate,
                (len(mine) - i - 1) / max(rate, 1e-9) / 60.0,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(f"{v}\t{r}\n" for v, r in bad))
    logger.info(
        "=== INTEGRITY_SHARD_DONE %d/%d checked=%d corrupt=%d -> %s ===",
        args.shard_index,
        args.num_shards,
        len(mine),
        len(bad),
        args.out,
    )


if __name__ == "__main__":
    main()
