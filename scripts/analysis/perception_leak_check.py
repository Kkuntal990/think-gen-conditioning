#!/usr/bin/env python3
"""Detect PLAN LEAKAGE in perception text — description that predicts, plans or instructs.

The perception arm's whole premise is that the VLM supplies a SYMBOL TABLE of the FIRST
frame (counts, discrete identities, coordinates, relations) and nothing else. A prediction
adds no information at inference — the DiT already has the first frame and the task text —
and Run A measured that channel at 0.5350 against 0.5866 for plain LoRA. So a perception
answer that quietly says what happens next is not a bonus; it reintroduces the disproven
signal and makes the arm uninterpretable.

``PERCEPTION_SYSTEM`` forbids exactly this, but a prompt is a request, not a guarantee. The
only gate that scales past eyeballing a handful of answers is a lexical one, and it has to
run over all 100 families before the 100k extraction, not after.

WHAT THIS IS AND IS NOT. It is a cheap, high-recall screen: every hit is a STRING MATCH, not
a judgement. Some hits are false positives ("the shapes are arranged in a **row** leading to
the **exit** sign" describes a drawn sign). Treat a nonzero rate as "read these", and the
per-family breakdown as the thing that localises a systematic failure. It cannot see
leakage phrased without any of these words, so a clean report is weak evidence, not proof.

Exclusions are load-bearing and each one is a real false positive seen in output:
``next to`` is spatial, not temporal; ``start`` appears in frame-visible labels like "the
start square"; ``track`` and ``path`` are scene nouns in the layout vocabulary.

Usage::

    python scripts/analysis/perception_leak_check.py \\
        --input /outputs/vbvr/plan_text/perception32b_SMOKE_strat \\
        --out /outputs/analysis/perception_leak_strat.json --show 8
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Each pattern is (regex, why). The `why` is printed with examples so a reviewer can tell a
# real leak from a false positive without re-deriving the intent of the pattern.
LEAK_PATTERNS: dict[str, tuple[tuple[str, str], ...]] = {
    # Says what happens later. The single most damaging class: it is the disproven channel.
    "prediction": (
        (r"\bwill\b", "future tense"),
        (r"\bwould\b", "conditional future"),
        (r"\bis\s+(?:about|going)\s+to\b", "imminent action"),
        # "ends" (verb) not bare "end": "a black arrow at the END of the x-axis" is spatial
        # and was 2 of the first 5 flags, all false. "ends of the bars" stays excluded too.
        (r"\b(?:ends|ending|finishes|finishing|concludes)\b(?!\s+of\b)", "states the end state"),
        (r"\beventually\b", "temporal projection"),
        (r"\bafterwards?\b", "temporal sequencing"),
        (r"\bsubsequently\b", "temporal sequencing"),
        # "next to" is spatial and extremely common in legitimate layout description, and so
        # is "adjacent TO THE NEXT square from left to right" -- both were observed false
        # positives. The lookbehind is fixed-width, which re requires.
        (r"(?<!to the )\bnext\b(?!\s+to\b)", "temporal 'next'"),
        (r"\bfinal(?:ly|\s+(?:frame|state|position))\b", "names the final state"),
    ),
    # Assigns purpose to an object. The frame shows a square; it does not show that the
    # square is where anything is supposed to go.
    "goal": (
        (r"\bgoals?\b", "names a goal"),
        (r"\btargets?\b", "names a target"),
        (r"\bdestinations?\b", "names a destination"),
        (r"\bobjectives?\b", "names an objective"),
        (r"\bfinish\s+line\b", "names a finish"),
    ),
    # Tells the model what ought to happen.
    "instruction": (
        (r"\bshould\b", "prescriptive"),
        (r"\bmust\b", "prescriptive"),
        (r"\bneeds?\s+to\b", "prescriptive"),
        (r"\bis\s+(?:meant|supposed)\s+to\b", "prescriptive"),
        (r"\bin\s+order\s+to\b", "purposive"),
    ),
    # States the task's rules, which the frame does not show.
    "rule": (
        (r"\brules?\b", "names a rule"),
        (r"\bconstraints?\b", "names a constraint"),
        (r"\b(?:allowed|permitted|forbidden|prohibited)\b", "states permissibility"),
        (r"\b(?:cannot|can't|may\s+not)\b", "states impossibility"),
    ),
    # Gives away the answer outright.
    "solution": (
        (r"\bsolutions?\b", "names a solution"),
        (r"\broutes?\b", "names a route"),
        (r"\bcorrect\b", "adjudicates correctness"),
        (r"\banswers?\b", "names an answer"),
    ),
}

_COMPILED: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {
    cat: tuple((re.compile(p, re.IGNORECASE), why) for p, why in pats)
    for cat, pats in LEAK_PATTERNS.items()
}


@dataclass
class LeakHit:
    """One matched span in one answer."""

    video: str
    family: str
    category: str
    pattern: str
    why: str
    context: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serialisable dict."""
        return {
            "video": self.video,
            "family": self.family,
            "category": self.category,
            "pattern": self.pattern,
            "why": self.why,
            "context": self.context,
        }


@dataclass
class LeakReport:
    """Aggregate leak statistics for one arm."""

    source: str
    n_rows: int
    n_empty: int
    n_flagged: int
    leak_frac: float
    by_category: dict[str, int] = field(default_factory=dict)
    by_family_frac: dict[str, float] = field(default_factory=dict)
    worst_families: list[tuple[str, float]] = field(default_factory=list)
    examples: list[dict[str, str]] = field(default_factory=list)
    max_leak_frac: float = 0.05
    passed: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable dict."""
        return {
            "source": self.source,
            "n_rows": self.n_rows,
            "n_empty": self.n_empty,
            "n_flagged": self.n_flagged,
            "leak_frac": self.leak_frac,
            "by_category": self.by_category,
            "by_family_frac": self.by_family_frac,
            "worst_families": self.worst_families,
            "examples": self.examples,
            "max_leak_frac": self.max_leak_frac,
            "passed": self.passed,
        }


def scan_answer(text: str) -> list[tuple[str, str, str, str]]:
    """Find every forbidden span in one perception answer.

    Args:
        text: The model's perception answer.

    Returns:
        ``(category, pattern, why, context)`` tuples, one per match.
    """
    hits: list[tuple[str, str, str, str]] = []
    for cat, pats in _COMPILED.items():
        for rx, why in pats:
            for m in rx.finditer(text):
                lo, hi = max(0, m.start() - 45), min(len(text), m.end() + 45)
                ctx = text[lo:hi].replace("\n", " ")
                hits.append((cat, rx.pattern, why, f"...{ctx}..."))
    return hits


def load_rows(input_path: Path) -> list[dict]:
    """Read perception records from a .jsonl file or a directory of them.

    Args:
        input_path: A ``*.jsonl`` file or a directory containing them.

    Returns:
        Parsed record dicts.
    """
    paths = sorted(input_path.glob("*.jsonl")) if input_path.is_dir() else [input_path]
    rows: list[dict] = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def build_report(rows: list[dict], source: str, max_leak_frac: float, show: int) -> LeakReport:
    """Aggregate per-answer scans into a report.

    Args:
        rows: Perception records with ``video`` and ``answer_text``.
        source: Human-readable input description.
        max_leak_frac: Fail above this flagged fraction.
        show: Number of examples to retain.

    Returns:
        The populated :class:`LeakReport`.
    """
    by_cat: collections.Counter[str] = collections.Counter()
    fam_total: collections.Counter[str] = collections.Counter()
    fam_flag: collections.Counter[str] = collections.Counter()
    examples: list[LeakHit] = []
    n_empty = 0
    n_flagged = 0

    for r in rows:
        video = str(r.get("video") or "")
        family = video.split("/")[0] if video else "<unknown>"
        text = (r.get("answer_text") or "").strip()
        fam_total[family] += 1
        if not text:
            n_empty += 1
            continue
        hits = scan_answer(text)
        if not hits:
            continue
        n_flagged += 1
        fam_flag[family] += 1
        for cat, _, _, _ in {(c, p, w, x) for c, p, w, x in hits}:
            by_cat[cat] += 1
        if len(examples) < show:
            cat, pat, why, ctx = hits[0]
            examples.append(LeakHit(video, family, cat, pat, why, ctx))

    n_rows = len(rows)
    n_scored = max(1, n_rows - n_empty)
    leak_frac = n_flagged / n_scored
    by_family = {
        fam: (fam_flag[fam] / fam_total[fam]) for fam in sorted(fam_total) if fam_total[fam]
    }
    worst = sorted(by_family.items(), key=lambda kv: -kv[1])[:10]

    return LeakReport(
        source=source,
        n_rows=n_rows,
        n_empty=n_empty,
        n_flagged=n_flagged,
        leak_frac=round(leak_frac, 4),
        by_category=dict(by_cat.most_common()),
        by_family_frac={k: round(v, 4) for k, v in by_family.items()},
        worst_families=[(k, round(v, 4)) for k, v in worst],
        examples=[e.to_dict() for e in examples],
        max_leak_frac=max_leak_frac,
        passed=leak_frac <= max_leak_frac,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", required=True, help="a .jsonl of perception records, or a dir")
    p.add_argument("--out", default="", help="write the JSON report here")
    p.add_argument("--show", type=int, default=8, help="examples to include in the report")
    p.add_argument(
        "--max-leak-frac",
        type=float,
        default=0.05,
        help="exit non-zero when a larger fraction of answers is flagged",
    )
    return p.parse_args()


def main() -> None:
    """Screen one arm's perception text for plan leakage."""
    args = parse_args()
    path = Path(args.input)
    rows = load_rows(path)
    if not rows:
        logger.error("no records found under %s", path)
        sys.exit(2)

    rep = build_report(rows, str(path), args.max_leak_frac, args.show)

    logger.info(
        "rows=%d empty=%d flagged=%d leak_frac=%.4f (bar %.4f) -> %s",
        rep.n_rows,
        rep.n_empty,
        rep.n_flagged,
        rep.leak_frac,
        rep.max_leak_frac,
        "PASS" if rep.passed else "FAIL",
    )
    if rep.by_category:
        logger.info("by category: %s", rep.by_category)
    if rep.worst_families:
        logger.info("worst families:")
        for fam, frac in rep.worst_families:
            if frac > 0:
                logger.info("   %-58s %.3f", fam[:58], frac)
    for ex in rep.examples:
        logger.info("  [%s/%s] %s", ex["category"], ex["why"], ex["context"])

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep.to_dict(), indent=1), encoding="utf-8")
        logger.info("wrote %s", out)

    sys.exit(0 if rep.passed else 1)


if __name__ == "__main__":
    main()
