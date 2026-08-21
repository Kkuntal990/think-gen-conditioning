#!/usr/bin/env python
"""Make Wan's SILENT 512-token umT5 truncation LOUD for a set of conditioning texts.

Wan's ``shared_config.py`` sets ``text_len = 512`` for the umT5 text encoder and the
tokenizer is called with ``truncation=True`` — so anything past token 512 is dropped with
NO warning, no log line, and no change in loss. A conditioning arm can therefore ship a
beautiful 900-token perception description, train for 25k steps, and score exactly like the
arm whose description was 400 tokens, because the DiT never saw the tail. That failure is
invisible end-to-end; this script is the only place it becomes visible.

It matters more for PERCEPTION than it did for plans. The perception prompt (BindWeave,
arXiv:2510.00438; ELLA, arXiv:2403.05135) asks for SCENE → LAYOUT → SYMBOLS → INVENTORY,
ordered least-redundant-with-the-first-frame-VAE-latent first precisely BECAUSE the tail is
expendable (INVENTORY is appearance, which the latent already carries). But "expendable" is
a claim about WHICH section gets cut, and that claim has to be measured, not assumed. So the
report does not just count overflowing rows: it locates the truncation point per row and
names the section boundary it lands in, plus the sections lost outright. "12% overflow, all
of it inside INVENTORY" is a shippable arm; "12% overflow, 40 rows lose LAYOUT" is a broken
one.

Two counting modes:

* **Exact** — the real ``google/umt5-xxl`` tokenizer, the same one Wan loads
  (``scripts/eval/run_vbvr_bench.py`` passes ``<models>/Wan2.2-TI2V-5B/google/umt5-xxl`` as
  DiffSynth's ``tokenizer_config``). Point ``--tokenizer`` at that local directory; it is
  loaded with ``local_files_only=True`` so this never reaches the network.
* **Char estimate** — ``ceil(len(text) / 3.3)``, the same conservative chars-per-token proxy
  ``scripts/data/build_plan_metadata.py`` uses to trim early. 3.3 is measured LOW on purpose,
  so the estimate OVER-counts tokens and this gate errs toward complaining. It fires only when
  the tokenizer is unavailable (laptop / no PVC), emits a loud multi-line warning, and marks
  ``"exact": false`` in the JSON — pass ``--require-exact`` on the cluster to make an
  unavailable tokenizer a hard failure instead.

Usage:
  # the authoritative check: the composed video,prompt map that eval/train actually feeds umT5
  python token_budget_check.py --input /outputs/vbvr-bench/plan_text/prompt_map_perception.csv \\
      --tokenizer /outputs/models/Wan2.2-TI2V-5B/google/umt5-xxl \\
      --require-exact --max-overflow-frac 0.05 --out /outputs/analysis/token_budget.json

  # the raw generated perception text, before composition
  python token_budget_check.py --input /outputs/vbvr-bench/plan_text/perception32b/ \\
      --text-field answer_text
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Repo src/ on the path so this script can be run directly from a staged checkout
# (the cluster sets PYTHONPATH, a laptop invocation may not).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from think_gen.conditioning import (  # noqa: E402  (needs the sys.path line above)
    PERCEPTION_SECTION_NAMES,
    perception_header_match,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Wan's hard context for umT5 (shared_config.py `text_len`). Truncation there is SILENT.
TEXT_LEN_TOKENS = 512

# Conservative chars-per-token proxy, identical to scripts/data/build_plan_metadata.py so the
# two agree on what "over budget" means. Measured LOW => the estimate OVER-counts tokens.
CHARS_PER_TOKEN = 3.3

# Where Wan's own tokenizer lives on the PVC — the exact directory DiffSynth is handed as
# `tokenizer_config` (scripts/eval/run_vbvr_bench.py:292, scripts/train/overfit_vlm_cond.py:109).
DEFAULT_TOKENIZER_PATH = "/outputs/models/Wan2.2-TI2V-5B/google/umt5-xxl"
ESTIMATE_LABEL = f"char-estimate(chars/{CHARS_PER_TOKEN})"

# Section labels of the perception prompt, in emission order — IMPORTED, not re-declared,
# so this report can never attribute the truncation cut to the wrong section after a
# reorder. Ordered least-redundant-with-the-VAE-latent first, so the section that gets
# truncated is the APPEARANCE one (INVENTORY) rather than the symbol-table ones.
# Override with --sections for other schemas (the ENDSTATE arm's is
# "final frame,key steps,summary").
PERCEPTION_SECTIONS = PERCEPTION_SECTION_NAMES

# Pseudo-sections used when the cut lands outside any labelled span.
PREAMBLE = "<preamble>"  # before the first label — with the composed map this is the VBVR task
UNLABELLED = "<unlabelled>"  # the row carries no recognisable section labels at all

# Candidate text columns per input format, in priority order. JSONL from
# generate_plan_text.py carries BOTH `prompt` (the original VBVR task) and `answer_text` (the
# generated description), so the order differs by format and getting it backwards would
# measure the wrong string.
JSONL_TEXT_FIELDS = ("answer_text", "caption", "text", "prompt")
CSV_TEXT_FIELDS = ("prompt", "text")


def estimate_tokens(text: str) -> int:
    """Character-proxy token count (the offline fallback).

    Args:
        text: The conditioning string.

    Returns:
        ``ceil(len(text) / CHARS_PER_TOKEN)`` — an over-estimate by construction.
    """
    return int(math.ceil(len(text) / CHARS_PER_TOKEN))


def make_token_counter(
    tokenizer_path: str, require_exact: bool
) -> tuple[Callable[[str], int], str, bool]:
    """Build a token-counting function, preferring the real umT5 tokenizer.

    ``transformers`` is imported INSIDE the function so this script stays importable (and
    testable) on a laptop with neither transformers nor the PVC mounted.

    Args:
        tokenizer_path: Local directory holding the ``google/umt5-xxl`` tokenizer files.
            Empty string skips the load and goes straight to the estimate.
        require_exact: Raise instead of falling back to the character estimate.

    Returns:
        ``(count_fn, label, exact)`` — the counter, a human label for the report, and whether
        the count is the real tokenizer's.

    Raises:
        SystemExit: ``require_exact`` was set and the tokenizer could not be loaded.
    """
    reason = "no --tokenizer given"
    if tokenizer_path:
        try:
            from transformers import AutoTokenizer  # noqa: PLC0415 - heavy, load-on-demand

            tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)

            def count_exact(text: str) -> int:
                # add_special_tokens=True keeps the trailing </s> that Wan's encoder also
                # sees: an off-by-one in the SAFE direction.
                return len(tok(text, add_special_tokens=True)["input_ids"])

            logger.info("tokenizer: exact umT5 from %s", tokenizer_path)
            return count_exact, tokenizer_path, True
        except Exception as exc:  # noqa: BLE001 - any load failure degrades the same way
            reason = f"{type(exc).__name__}: {exc}"

    if require_exact:
        raise SystemExit(
            f"--require-exact set but the umT5 tokenizer at {tokenizer_path!r} is unusable "
            f"({reason}). Refusing to gate a 512-token budget on a character estimate."
        )
    logger.warning("=" * 78)
    logger.warning("!!! umT5 TOKENIZER UNAVAILABLE (%s)", reason)
    logger.warning(
        "!!! FALLING BACK to the character estimate: tokens ~= chars / %s.", CHARS_PER_TOKEN
    )
    logger.warning("!!! It over-counts by design, so overflow here is an UPPER bound and the")
    logger.warning(
        "!!! per-section attribution is approximate. Re-run with --tokenizer %s",
        DEFAULT_TOKENIZER_PATH,
    )
    logger.warning("!!! (or --require-exact) before trusting these numbers for a launch decision.")
    logger.warning("=" * 78)
    return estimate_tokens, ESTIMATE_LABEL, False


def _section_match(text: str, name: str, pos: int) -> re.Match[str] | None:
    """Find one section label at or after ``pos``.

    Thin delegation to ``think_gen.conditioning.perception_header_match`` — the SINGLE
    source of truth for header syntax. This function used to carry its own copy of the
    pattern; the copies drifted apart the first time the pattern was tightened, which
    moves truncations into the wrong section without changing any count, so the duplicate
    was deleted rather than re-synced.

    Args:
        text: Full row text.
        name: Section label to find.
        pos: Character offset to search from.

    Returns:
        The match, or ``None``.
    """
    try:
        return perception_header_match(text, name, pos)
    except KeyError:
        # --sections allows non-PERCEPTION schemas (the ENDSTATE arm's is
        # "final frame,key steps,summary"), which conditioning.py knows nothing about.
        # Same shape as the shared pattern: line-anchored label, optional markdown
        # emphasis and ordinal lead-in, terminated by a colon.
        pattern = (
            rf"^[^\S\n]*(?:\*\*|__)?(?:(?:first|then|next|finally|lastly)\s*,?\s*)?"
            rf"(?:the\s+)?(?:\*\*|__)?{re.escape(name)}\b(?:\*\*|__)?[^\S\n]*:"
        )
        return re.compile(pattern, flags=re.IGNORECASE | re.MULTILINE).search(text, pos)


def find_sections(text: str, names: Sequence[str]) -> list[tuple[str, int]]:
    """Locate the section labels present in one row, in schema order.

    Labels are searched strictly left-to-right (each starts after the previous one's match),
    so a later section mentioning an earlier section's word cannot create a bogus boundary.
    Missing sections are simply absent from the result — that is itself a finding.

    Args:
        text: Full row text.
        names: Section labels in emission order.

    Returns:
        ``[(name, start_char), ...]`` with strictly increasing ``start_char``.
    """
    out: list[tuple[str, int]] = []
    pos = 0
    for name in names:
        m = _section_match(text, name, pos)
        if m is None:
            continue
        out.append((name, m.start()))
        pos = m.end()
    return out


def truncation_char_index(text: str, count_tokens: Callable[[str], int], budget: int) -> int:
    """Character offset where a ``budget``-token truncation cuts ``text``.

    Binary search over character prefixes rather than a decode of the first ``budget`` token
    ids: it needs no offset mapping (sentencepiece fast tokenizers are not guaranteed to give
    one), costs ~log₂(len) tokenizations, and works identically for the char estimate. Assumes
    token count is non-decreasing in prefix length, which holds for sentencepiece/BPE.

    Args:
        text: Full row text.
        count_tokens: Token counter.
        budget: Token budget.

    Returns:
        ``len(text)`` when the row fits; otherwise the length of the longest prefix that fits.
    """
    if count_tokens(text) <= budget:
        return len(text)
    lo, hi = 0, len(text)  # invariant: text[:lo] fits, text[:hi] does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count_tokens(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def section_at(sections: Sequence[tuple[str, int]], cut: int) -> str:
    """Name the section the truncation point falls inside.

    Args:
        sections: Output of :func:`find_sections`.
        cut: Character offset of the cut.

    Returns:
        The section label, ``PREAMBLE`` when the cut precedes every label, or ``UNLABELLED``
        when the row has no labels at all.
    """
    if not sections:
        return UNLABELLED
    current = PREAMBLE
    for name, start in sections:
        if start <= cut:
            current = name
        else:
            break
    return current


def percentile(values: list[int], q: float) -> int:
    """Nearest-rank percentile of a SORTED list (same idiom as build_plan_metadata.py).

    Args:
        values: Sorted values.
        q: Quantile in [0, 1].

    Returns:
        The value at that rank, or 0 for an empty list.
    """
    if not values:
        return 0
    return values[min(len(values) - 1, int(q * len(values)))]


@dataclass
class RowStat:
    """Per-row token accounting.

    Attributes:
        row_id: Clip id (the ``video`` column/field when present, else the row index).
        n_chars: Character length of the measured text.
        n_tokens: Token length under the active counter.
        overflow: Whether ``n_tokens`` exceeds the budget.
        cut_section: Section the truncation lands in (``""`` when it does not truncate).
        lost_sections: Sections that start entirely past the cut.
        lost_chars: Characters dropped by the truncation.
    """

    row_id: str
    n_chars: int
    n_tokens: int
    overflow: bool
    cut_section: str
    lost_sections: list[str]
    lost_chars: int

    def to_dict(self) -> dict[str, object]:
        """Return the row stat as a JSON-serialisable dict."""
        return asdict(self)


@dataclass
class TokenBudgetReport:
    """Aggregate umT5 budget report for one file/arm.

    Attributes:
        source: Input path(s) measured.
        text_field: Which column/field was tokenised.
        tokenizer: Tokenizer path, or the char-estimate label.
        exact: False when the character estimate was used.
        budget: Token budget checked against (Wan's ``text_len``).
        sections: Section schema used for truncation attribution.
        n_rows: Rows measured.
        n_empty: Rows whose text was empty (skipped from the distribution).
        token_min/p50/p90/p99/max: Token-length distribution.
        n_overflow: Rows exceeding ``budget``.
        overflow_frac: ``n_overflow / n_rows``.
        max_overflow_frac: The gate threshold.
        passed: ``overflow_frac <= max_overflow_frac``.
        truncation_section: Cut-section histogram over overflowing rows.
        sections_lost: Per-section count of rows that lose it entirely.
        section_presence: Per-section count of rows where the label was found at all.
        lost_chars_p50/max: Characters dropped, over overflowing rows.
        worst_rows: The longest rows, for eyeballing.
    """

    source: str
    text_field: str
    tokenizer: str
    exact: bool
    budget: int
    sections: list[str]
    n_rows: int
    n_empty: int
    token_min: int
    token_p50: int
    token_p90: int
    token_p99: int
    token_max: int
    n_overflow: int
    overflow_frac: float
    max_overflow_frac: float
    passed: bool
    truncation_section: dict[str, int]
    sections_lost: dict[str, int]
    section_presence: dict[str, int]
    lost_chars_p50: int
    lost_chars_max: int
    worst_rows: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Return the report as a JSON-serialisable dict."""
        return asdict(self)


def analyze(
    rows: Sequence[tuple[str, str]],
    count_tokens: Callable[[str], int],
    budget: int,
    sections: Sequence[str],
    max_overflow_frac: float,
    top_n: int = 5,
) -> TokenBudgetReport:
    """Measure the token-length distribution and attribute every truncation to a section.

    Args:
        rows: ``(row_id, text)`` pairs.
        count_tokens: Token counter from :func:`make_token_counter`.
        budget: Token budget (Wan's ``text_len``).
        sections: Section labels in emission order.
        max_overflow_frac: Gate threshold on the overflowing fraction.
        top_n: How many longest rows to keep in the report.

    Returns:
        The populated :class:`TokenBudgetReport` (``source``/``text_field`` are filled by the
        caller, which knows the provenance).
    """
    stats: list[RowStat] = []
    n_empty = 0
    presence: dict[str, int] = {name: 0 for name in sections}
    lost: dict[str, int] = {name: 0 for name in sections}
    cut_hist: dict[str, int] = {}

    for row_id, text in rows:
        if not text.strip():
            n_empty += 1
            continue
        found = find_sections(text, sections)
        for name, _ in found:
            presence[name] += 1
        n_tokens = count_tokens(text)
        if n_tokens <= budget:
            stats.append(RowStat(row_id, len(text), n_tokens, False, "", [], 0))
            continue
        cut = truncation_char_index(text, count_tokens, budget)
        cut_section = section_at(found, cut)
        lost_here = [name for name, start in found if start > cut]
        for name in lost_here:
            lost[name] += 1
        cut_hist[cut_section] = cut_hist.get(cut_section, 0) + 1
        stats.append(
            RowStat(row_id, len(text), n_tokens, True, cut_section, lost_here, len(text) - cut)
        )

    tokens = sorted(s.n_tokens for s in stats)
    overflow = [s for s in stats if s.overflow]
    lost_chars = sorted(s.lost_chars for s in overflow)
    n_rows = len(stats)
    frac = len(overflow) / n_rows if n_rows else 0.0
    worst = sorted(stats, key=lambda s: s.n_tokens, reverse=True)[:top_n]

    return TokenBudgetReport(
        source="",
        text_field="",
        tokenizer="",
        exact=True,
        budget=budget,
        sections=list(sections),
        n_rows=n_rows,
        n_empty=n_empty,
        token_min=tokens[0] if tokens else 0,
        token_p50=percentile(tokens, 0.5),
        token_p90=percentile(tokens, 0.9),
        token_p99=percentile(tokens, 0.99),
        token_max=tokens[-1] if tokens else 0,
        n_overflow=len(overflow),
        overflow_frac=round(frac, 6),
        max_overflow_frac=max_overflow_frac,
        passed=frac <= max_overflow_frac,
        truncation_section=dict(sorted(cut_hist.items(), key=lambda kv: -kv[1])),
        sections_lost=lost,
        section_presence=presence,
        lost_chars_p50=percentile(lost_chars, 0.5),
        lost_chars_max=lost_chars[-1] if lost_chars else 0,
        worst_rows=[s.to_dict() for s in worst],
    )


def _pick_field(keys: Sequence[str], explicit: str, candidates: Sequence[str]) -> str:
    """Choose which column/field carries the conditioning text.

    Args:
        keys: Keys present in the first record.
        explicit: ``--text-field`` value, or ``""`` to auto-detect.
        candidates: Format-specific priority order.

    Returns:
        The chosen key.

    Raises:
        SystemExit: The explicit field is missing, or no candidate matched.
    """
    if explicit:
        if explicit not in keys:
            raise SystemExit(f"--text-field {explicit!r} not in record keys {sorted(keys)}")
        return explicit
    for cand in candidates:
        if cand in keys:
            return cand
    raise SystemExit(f"no text field found; record keys are {sorted(keys)} — pass --text-field")


def read_rows(path: Path, text_field: str, id_field: str) -> tuple[list[tuple[str, str]], str]:
    """Read ``(row_id, text)`` pairs from a JSONL file, a CSV, or a directory of JSONLs.

    CSVs are parsed with a real ``csv`` reader and a raised field-size limit: ~5% of VBVR
    prompts contain embedded newlines, so the file has multi-line quoted fields that line
    tools silently mangle.

    Args:
        path: ``.csv`` file, ``.jsonl`` file, or a directory scanned for ``*.jsonl``.
        text_field: Column/field to measure, or ``""`` to auto-detect.
        id_field: Field used as the row id when present.

    Returns:
        ``(rows, resolved_text_field)``.

    Raises:
        SystemExit: Nothing readable was found.
    """
    rows: list[tuple[str, str]] = []
    # Resolved from the FIRST record even when --text-field was given explicitly, so a typo'd
    # column fails loudly instead of measuring a file full of empty strings (which would read
    # as "0% overflow, gate passed" — the exact silent-pass this script exists to prevent).
    resolved = ""

    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
        if not files:
            raise SystemExit(f"no *.jsonl under {path}")
    else:
        files = [path]

    if files[0].suffix.lower() == ".csv":
        csv.field_size_limit(10**9)
        with open(files[0], newline="", encoding="utf-8") as fin:
            reader = csv.DictReader(fin)
            for i, rec in enumerate(reader):
                if not resolved:
                    resolved = _pick_field(list(rec.keys()), text_field, CSV_TEXT_FIELDS)
                rows.append((str(rec.get(id_field) or i), (rec.get(resolved) or "")))
    else:
        for fp in files:
            with open(fp, encoding="utf-8") as fin:
                for i, line in enumerate(fin):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        # A torn last line is normal: the producers append + flush per batch.
                        logger.warning("skipping unparseable line %d of %s", i + 1, fp.name)
                        continue
                    if not resolved:
                        resolved = _pick_field(list(rec.keys()), text_field, JSONL_TEXT_FIELDS)
                    rows.append(
                        (str(rec.get(id_field) or f"{fp.name}:{i}"), rec.get(resolved) or "")
                    )

    if not rows:
        raise SystemExit(f"no rows read from {path}")
    return rows, resolved


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", required=True, help="video,prompt CSV, a .jsonl, or a dir of *.jsonl")
    p.add_argument(
        "--text-field",
        default="",
        help="column/field to measure; default auto (CSV: prompt; JSONL: answer_text)",
    )
    p.add_argument("--id-field", default="video", help="field used as the row id")
    p.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER_PATH,
        help="LOCAL dir of the google/umt5-xxl tokenizer Wan loads; '' forces the estimate",
    )
    p.add_argument(
        "--require-exact",
        action="store_true",
        help="fail instead of falling back to the character estimate",
    )
    p.add_argument("--text-len", type=int, default=TEXT_LEN_TOKENS, help="Wan's umT5 text_len")
    p.add_argument(
        "--sections",
        default=",".join(PERCEPTION_SECTIONS),
        help="comma-separated section labels in emission order",
    )
    p.add_argument(
        "--max-overflow-frac",
        type=float,
        default=0.02,
        help="exit non-zero when a larger fraction of rows exceeds the budget",
    )
    p.add_argument("--top-n", type=int, default=5, help="longest rows to include in the report")
    p.add_argument("--out", default="", help="write the JSON report here")
    return p.parse_args()


def main() -> None:
    """Measure one arm's conditioning texts against Wan's umT5 budget."""
    args = parse_args()
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    rows, text_field = read_rows(Path(args.input), args.text_field, args.id_field)
    count_tokens, label, exact = make_token_counter(args.tokenizer, args.require_exact)

    report = analyze(
        rows, count_tokens, args.text_len, sections, args.max_overflow_frac, args.top_n
    )
    report.source = str(args.input)
    report.text_field = text_field
    report.tokenizer = label
    report.exact = exact

    logger.info(
        "rows=%d empty=%d field=%r tokenizer=%s exact=%s",
        report.n_rows,
        report.n_empty,
        report.text_field,
        report.tokenizer,
        report.exact,
    )
    logger.info(
        "umT5 tokens: min=%d p50=%d p90=%d p99=%d max=%d (budget %d)",
        report.token_min,
        report.token_p50,
        report.token_p90,
        report.token_p99,
        report.token_max,
        report.budget,
    )
    logger.info(
        "OVERFLOW: %d/%d rows = %.2f%% (limit %.2f%%) -> %s",
        report.n_overflow,
        report.n_rows,
        100 * report.overflow_frac,
        100 * report.max_overflow_frac,
        "PASS" if report.passed else "FAIL",
    )
    if report.n_overflow:
        logger.info("truncation lands in: %s", json.dumps(report.truncation_section))
        logger.info("sections lost entirely: %s", json.dumps(report.sections_lost))
        logger.info("chars dropped: p50=%d max=%d", report.lost_chars_p50, report.lost_chars_max)
    logger.info("section presence: %s", json.dumps(report.section_presence))

    print("\n===== umT5 TOKEN BUDGET REPORT =====")
    print(json.dumps(report.to_dict(), indent=1))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fout:
            json.dump(report.to_dict(), fout, indent=1)
        logger.info("wrote %s", out_path)

    # Non-zero exit is the whole point: this runs as a gate between generation and training,
    # where the alternative is umT5 quietly eating the tail for 25k steps.
    if not report.passed:
        raise SystemExit(
            f"{report.n_overflow}/{report.n_rows} rows ({report.overflow_frac:.2%}) exceed "
            f"umT5 text_len={report.budget}, above the {report.max_overflow_frac:.2%} limit — "
            f"truncation lands in {json.dumps(report.truncation_section)}"
        )


if __name__ == "__main__":
    main()
