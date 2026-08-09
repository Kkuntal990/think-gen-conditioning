#!/usr/bin/env python
"""Re-assign plan text to the WRONG clip within the same family — the negative control.

Why this exists. If the oracle-plan arm beats the plain baseline, there are two
explanations and the score alone cannot separate them:
  (a) the DiT is using the plan's CONTENT (what we want to prove), or
  (b) the DiT merely benefits from a longer, richer, more descriptive prompt — any
      plausible-sounding text about "a green circle in the top-left" would do.
Shuffling breaks (a) while preserving (b) almost exactly: the swapped plan comes from the
SAME family, so it has the same vocabulary, same length distribution, same phrasing and
same schema — it is simply about a different instance. If the shuffled arm scores as well
as the oracle arm, the gain was never about correctness.

WITHIN-FAMILY, not global, matters. A globally shuffled plan would describe a totally
different KIND of scene (a maze plan on a colour-mixing clip) and the model could plausibly
notice the mismatch and ignore it, which would understate the confound rather than test it.
Same-family is the adversarial choice.

What is shuffled. Only the plan record's ``video`` key is re-pointed, so downstream
``build_plan_metadata.py`` composes clip B's ORIGINAL TASK PROMPT with clip A's PLAN. The
task prompt must always match its own clip — permuting whole composed prompts would change
the task the model is asked to perform and would not be a control at all.

A derangement is used (no clip keeps its own plan). Families too small to derange (size 1)
are reported and left unshuffled; on VBVR-Bench every family has 5 samples, so this should
report zero.

Usage:
    python shuffle_plan_text.py --text-dir <oracle text dir> --out <shuffled dir> [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def family_of(video: str) -> str:
    """Family key for a clip path.

    VBVR paths look like ``<split>/<generator>_data-generator/<idx>/ground_truth.mp4`` for
    the bench and ``<generator>/<task>/<sample>/ground_truth.mp4`` for train; in both the
    generator directory is the family, and it is the second-to-last-but-two component.

    Args:
        video: Relative clip path.

    Returns:
        The generator/family directory name.
    """
    parts = [p for p in video.split("/") if p]
    return parts[-3] if len(parts) >= 3 else (parts[0] if parts else "")


def derange(items: list[Any], rng: random.Random) -> list[Any]:
    """Return a permutation with NO element left in its original position.

    Rejection sampling: for the small groups here (VBVR families are 5 clips) the expected
    number of retries is under 3, since the probability a random permutation is a
    derangement tends to 1/e.

    Args:
        items: Items to permute (len >= 2).
        rng: Seeded RNG.

    Returns:
        A deranged copy.

    Raises:
        ValueError: If ``items`` has fewer than 2 elements (no derangement exists).
    """
    if len(items) < 2:
        raise ValueError("a derangement needs at least 2 items")
    idx = list(range(len(items)))
    for _ in range(1000):
        shuffled = idx[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(idx, shuffled)):
            return [items[i] for i in shuffled]
    # Deterministic fallback: a single cyclic rotation is always a derangement.
    return items[1:] + items[:1]


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text-dir", required=True, type=Path, help="dir of shard-*.jsonl")
    p.add_argument("--out", required=True, type=Path, help="output dir for shard-000.jsonl")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_records(text_dir: Path) -> list[dict[str, Any]]:
    """Read every ``shard-*.jsonl`` record from a plan-text dir."""
    recs: list[dict[str, Any]] = []
    for p in sorted(text_dir.glob("shard-*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    return recs


def shuffle_within_family(
    recs: list[dict[str, Any]], seed: int = 0
) -> tuple[list[dict[str, Any]], int, list[str]]:
    """Re-point each record's ``video`` to a different clip in the same family.

    Args:
        recs: Plan-text records, each with a ``video`` key.
        seed: RNG seed.

    Returns:
        ``(shuffled_records, n_shuffled, singleton_families)``.
    """
    rng = random.Random(seed)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_fam.setdefault(family_of(r["video"]), []).append(r)

    out: list[dict[str, Any]] = []
    n_shuffled = 0
    singletons: list[str] = []
    for fam in sorted(by_fam):
        group = sorted(by_fam[fam], key=lambda r: r["video"])
        if len(group) < 2:
            singletons.append(fam)
            out.extend(group)
            continue
        donors = derange(group, rng)
        for target, donor in zip(group, donors):
            rec = dict(donor)  # donor's PLAN ...
            rec["video"] = target["video"]  # ... attached to the target clip
            rec["shuffled_from"] = donor["video"]
            out.append(rec)
            n_shuffled += 1
    return out, n_shuffled, singletons


def main() -> None:
    """Write a within-family-shuffled copy of a plan-text dir."""
    args = parse_args()
    recs = load_records(args.text_dir)
    if not recs:
        raise SystemExit(f"no shard-*.jsonl records under {args.text_dir}")

    out_recs, n_shuffled, singletons = shuffle_within_family(recs, args.seed)
    kept = sum(1 for r in out_recs if r.get("shuffled_from") == r["video"])

    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "shard-000.jsonl"
    with open(dest, "w", encoding="utf-8") as fh:
        for r in out_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info("read %d records from %s", len(recs), args.text_dir)
    logger.info(
        "shuffled %d (%d families); wrote %s",
        n_shuffled,
        len(set(family_of(r["video"]) for r in out_recs)),
        dest,
    )
    if singletons:
        logger.warning(
            "%d single-clip families left UNSHUFFLED (cannot derange): %s",
            len(singletons),
            ", ".join(singletons[:5]),
        )
    if kept:
        raise SystemExit(f"BUG: {kept} clips kept their own plan; this is not a control")
    logger.info("OK: no clip retained its own plan")


if __name__ == "__main__":
    main()
