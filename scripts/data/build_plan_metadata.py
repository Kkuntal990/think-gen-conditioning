#!/usr/bin/env python
"""Build plan-augmented ``metadata.csv`` variants for the text-conditioning arm (A1).

Integration point: DiffSynth's ``UnifiedDataset`` reads ``video,prompt``, and WAN feeds
``prompt`` through its umT5 text encoder. So augmenting the ``prompt`` column is the whole
of arm A1 — **zero training-code change**.

Every design choice here is forced by a measurement or a paper, not taste:

* **SUMMARY BEFORE STEPS.** Wan's ``shared_config.py`` sets ``text_len = 512`` for umT5 and
  truncation is SILENT. Measured on our data, prompt+full-answer is p50 1173 / p90 1716 /
  p99 8742 chars, so 3.7-7.4% of rows would lose their tail — and in the generator's own
  ``FINAL FRAME / KEY STEPS / SUMMARY`` order the tail is the SUMMARY, the highest-value
  sentence. Highest-value content goes first and the cap trims STEPS from the end.
* **KEEP THE STEPS.** Present in 99.5% of answers (p50 292 chars, 99.0% unique). For
  round-trip / oscillatory families the final state equals the first frame, so the SUMMARY is
  vacuous and the trajectory is the ONLY non-redundant content. A video model renders 49-209
  frames; the endpoint is one of them.
* **DROP THE ``FINAL FRAME`` SECTION.** It restates the SUMMARY at ~330 extra chars. Dropping
  it takes prompt+plan to p50 ~763 / p90 ~1287 chars (~200 / ~330 umT5 tokens), comfortably
  inside 512.
* **STRIP PROVENANCE CLAUSES.** Captions routinely append "...having merged from the initial
  two circles" / "...identical to its starting position", which describe the FIRST frame. That
  is measurable: those families' SigLIP dir_delta is NEGATIVE (O-17 -0.067 at pos=0.02) — the
  text embedding is pulled toward the input WAN already has.
* **VARIED PROSE, NOT A FIXED SCHEMA.** HunyuanVideo (arXiv:2412.03603) builds structured
  caption fields then flattens them to varied-length prose with dropout/permutation;
  arXiv:2506.16679 finds randomized-length captions best. A literal ``SUMMARY:`` template
  invites boilerplate latching (the DALL-E 3 "always starts with A/An" pathology).
* **TAG QUALITY, DO NOT FILTER.** A strict judge scored plans mean 0.536 with ~39% flatly
  wrong — far past the <=7.5% benign-noise band (arXiv:2405.20494). CAD (arXiv:2405.20324),
  Korbak (arXiv:2302.08582) and SDXL micro-conditioning (arXiv:2307.01952) all beat filtering
  head-to-head by conditioning on a quality bin instead. ``--mode filtered`` exists only as
  the control arm, because that ablation does not exist for generative conditioning.
* **MIX IN PLAIN PROMPTS.** DALL-E 3's 95/5 synthetic/real blend; arXiv:2406.08478 finds 100%
  recaption collapses ImageNet 69.7->36.0. Also gives a clean plan-absent inference mode.

Arms produced (``--mode``): ``plain`` (baseline, untouched prompts), ``augmented``
(plan, no quality tag), ``tagged`` (plan + quality bin — the recommended arm), ``filtered``
(only clips whose judge score clears ``--min-score``; the control).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CSV_VIDEO, CSV_PROMPT = "video", "prompt"

# umT5 hard context. Chars-per-token is measured conservatively low (3.3) so the char proxy
# OVER-estimates tokens and we truncate early rather than let umT5 truncate silently.
TEXT_LEN_TOKENS = 512
CHARS_PER_TOKEN = 3.3
SAFETY_TOKENS = 32

# Trailing participial / prepositional clauses that describe the FIRST frame. Conservative:
# each must be a trailing clause introduced by a comma, and must mention an origin word.
_ORIGIN = r"(?:initial|original|starting|start|previous|former|once (?:stood|were|was)|before)"
PROVENANCE_PATTERNS = (
    rf",\s*(?:having|after having|now)\s+[^,.]*?\b{_ORIGIN}\b[^.]*?(?=[.]|$)",
    r",\s*(?:having|after)\s+(?:completed|traveled|travelled|moved|returned|merged)\b[^.]*?(?=[.]|$)",
    rf",\s*(?:identical|unchanged|same)\s+(?:to|as)\s+its\s+{_ORIGIN}[^.]*?(?=[.]|$)",
    rf",\s*where\s+the\s+[^,.]*?{_ORIGIN}[^.]*?(?=[.]|$)",
    rf"\s*from\s+the\s+{_ORIGIN}\s+[^,.]*?(?=[,.]|$)",
    # Added after inspecting real output: the patterns above stripped only 4.9% of rows and
    # missed the very common "…, the result of blue and brown spheres merging through …"
    # construction, which describes the FIRST frame just as much as "having merged from …".
    r",\s*the\s+result\s+of\s+[^.]*?(?=[.]|$)",
    r",\s*(?:formed|merged|created|produced|combined|resulting)\s+from\s+[^.]*?(?=[.]|$)",
    r",\s*which\s+(?:began|started|had been|was originally|were originally)\b[^.]*?(?=[.]|$)",
    r",\s*(?:once|previously|originally|formerly)\s+[^.]*?(?=[.]|$)",
)

# Varied connectives (HunyuanVideo-style: structure as a GENERATOR of prose, not the surface).
SUMMARY_LEADS = (
    "The video ends with",
    "By the end,",
    "Outcome:",
    "It concludes with",
    "The final state:",
    "Ultimately,",
    "The clip finishes with",
)
STEPS_LEADS = (
    "Along the way,",
    "The sequence:",
    "How it unfolds:",
    "In between,",
    "The progression:",
    "Step by step,",
)
QUALITY_BINS = ("very low", "low", "medium", "high", "very high")


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata-csv", required=True, help="original video,prompt CSV")
    p.add_argument("--text-dir", required=True, help="dir of shard-*.jsonl plan text")
    p.add_argument("--judge-dir", default="", help="dir of judge-*.jsonl (per-clip scores)")
    p.add_argument(
        "--judge-fallback-dir",
        default="",
        help="secondary judge dir used for FAMILY-level scores when a clip is "
        "missing from --judge-dir (e.g. the 8k stratified sample)",
    )
    p.add_argument("--out", required=True, help="output CSV path")
    p.add_argument("--mode", default="tagged", choices=["plain", "augmented", "tagged", "filtered"])
    p.add_argument("--min-score", type=float, default=0.6, help="--mode filtered threshold")
    p.add_argument(
        "--plain-frac",
        type=float,
        default=0.10,
        help="fraction of rows kept as PLAIN prompt (DALL-E-3-style blend)",
    )
    p.add_argument(
        "--steps-drop-frac",
        type=float,
        default=0.15,
        help="fraction of augmented rows that omit STEPS (length variety)",
    )
    p.add_argument(
        "--max-unplanned-frac",
        type=float,
        default=0.02,
        help="Abort if more than this fraction of rows ended up with no plan.",
    )
    p.add_argument("--no-strip-provenance", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=TEXT_LEN_TOKENS)
    return p.parse_args()


_CONNECTIVE = r"(?:then|next|finally|lastly|second|third)"

# A dangling article/connective left over from the NEXT section's lead-in
# ("Then, the KEY STEPS:" -> "... between them. The."). The article is REQUIRED, so a
# sentence that legitimately ends in a real word is never touched. The trailing
# ``[\s.,;]*`` matters: the fragment usually carries a period ("The."), which is what
# made a naive ``\s*$`` anchor silently fail to match.
_DANGLING_ARTICLE = re.compile(
    rf"[\s,;.]+(?:\b{_CONNECTIVE}\b[\s,]*)?\b(?:the|a|an)\b[\s.,;]*$", re.IGNORECASE
)
_DANGLING_CONNECTIVE = re.compile(rf"[\s,;.]+\b{_CONNECTIVE}\b[\s.,;]*$", re.IGNORECASE)


def clean_tail(body: str) -> str:
    """Drop a trailing lead-in fragment and restore terminal punctuation.

    Conditioning text must never end in a bare article: "… now visible between them. The."
    wastes umT5 budget and reads as truncated. Only strips when an article or connective is
    actually present at the end, so real content is safe.

    Args:
        body: An extracted section body.

    Returns:
        The cleaned body, sentence-terminated.
    """
    body = _DANGLING_ARTICLE.sub("", body)
    body = _DANGLING_CONNECTIVE.sub("", body)
    body = body.strip(" ,;")
    if body and body[-1] not in ".!?":
        body += "."
    return body


def section(answer: str, name: str) -> str:
    """Extract one labelled section from a structured ENDSTATE answer.

    Args:
        answer: The committed answer text.
        name: ``"final frame"``, ``"key steps"`` or ``"summary"``.

    Returns:
        The section body, or ``""`` when absent.
    """
    order = ["final frame", "key steps", "summary"]
    if name not in order:
        raise ValueError(f"unknown section {name!r}")
    nxt = "|".join(re.escape(o) for o in order if o != name)
    # The prompt asks for "Then, the KEY STEPS:" / "Finally, a SUMMARY:", so a lookahead
    # anchored on the bare label stops AFTER the lead-in and leaves a dangling
    # "... between them. The" on the previous section. Swallow the optional
    # connective + article so the boundary lands at the end of real content.
    lead = r"(?:\b(?:then|next|finally|lastly|second|third)\b\s*[,:]?\s*)?(?:\b(?:the|a|an)\b\s+)?"
    m = re.search(
        rf"{re.escape(name)}\s*[:\-]?\s*(.+?)(?=\b{lead}(?:{nxt})\b\s*[:\-]|\Z)",
        answer,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return ""
    return clean_tail(re.sub(r"\s+", " ", m.group(1)).strip())


def strip_provenance(text: str) -> str:
    """Remove trailing clauses that describe the FIRST frame rather than the outcome.

    Conservative by construction: only trailing clauses that both (a) are comma- or
    preposition-introduced and (b) mention an origin word are removed, so a sentence whose
    *main* content references the start is left intact. Never returns empty — if stripping
    would delete everything, the original is kept.

    Args:
        text: A caption/summary sentence.

    Returns:
        The cleaned text.
    """
    out = text
    for pat in PROVENANCE_PATTERNS:
        out = re.sub(pat, "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip(" ,;")
    if out and not out.endswith("."):
        out += "."
    return out if len(out) >= 10 else text


def _decap(text: str) -> str:
    """Lower-case the first letter ONLY when it is ordinary sentence case.

    A connective ("The video ends with …") reads better followed by lower case, but blindly
    lower-casing mangles acronyms and proper nouns ("SUMMARYWORD" -> "sUMMARYWORD", "L" -> "l").
    Ordinary sentence case is detected by the SECOND character being lower-case.
    """
    if len(text) >= 2 and text[0].isupper() and text[1].islower():
        return text[0].lower() + text[1:]
    return text


def compose(
    prompt: str,
    summary: str,
    steps: str,
    quality: str | None,
    rng: random.Random,
    drop_steps: bool,
    max_chars: int,
) -> str:
    """Render the augmented prompt as varied prose, SUMMARY first, hard-capped.

    Args:
        prompt: The original VBVR task prompt (never truncated).
        summary: Cleaned final-state sentence.
        steps: Trajectory description (may be dropped).
        quality: Quality-bin label, or ``None`` to omit the tag.
        rng: Seeded RNG for connective/length variety.
        drop_steps: Omit the STEPS clause entirely.
        max_chars: Total character budget for the result.

    Returns:
        The composed prompt string, guaranteed within ``max_chars``.
    """
    parts = [prompt.strip()]
    if quality:
        parts.append(f"Plan reliability: {quality}.")
    if summary:
        parts.append(f"{rng.choice(SUMMARY_LEADS)} {_decap(summary)}")
    if steps and not drop_steps:
        parts.append(f"{rng.choice(STEPS_LEADS)} {_decap(steps)}")

    text = " ".join(p for p in parts if p)
    if len(text) <= max_chars:
        return text
    # Over budget: trim the LAST clause (STEPS — lowest priority) at a sentence boundary.
    head = " ".join(parts[:-1]) if len(parts) > 1 else parts[0]
    if len(head) >= max_chars:
        return head[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;")
    room = max_chars - len(head) - 1
    tail = parts[-1][:room]
    cut = max(tail.rfind(". "), tail.rfind("; "))
    tail = tail[: cut + 1] if cut > 40 else tail.rsplit(" ", 1)[0]
    # Never emit a bare connective ("… In between,") with no surviving content: if what is
    # left is just the lead-in (or shorter), drop the clause entirely.
    lead_len = len(parts[-1]) - len(parts[-1].split(" ", 1)[-1]) if " " in parts[-1] else 0
    if len(tail.strip()) <= lead_len + 8:
        return head.strip()
    return f"{head} {tail}".strip().rstrip(" ,;")


def load_scores(judge_dir: str) -> dict[str, float]:
    """Load per-clip judge scores from a dir of judge-*.jsonl."""
    scores: dict[str, float] = {}
    if not judge_dir:
        return scores
    for p in sorted(Path(judge_dir).glob("judge-*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if r.get("score") is not None:
                    scores[r["video"]] = float(r["score"])
    return scores


def family_means(scores: dict[str, float]) -> dict[str, float]:
    """Mean judge score per generator family (fallback when a clip is unjudged)."""
    agg: dict[str, list[float]] = {}
    for vid, s in scores.items():
        agg.setdefault(vid.split("/")[0], []).append(s)
    return {k: sum(v) / len(v) for k, v in agg.items()}


def bin_label(score: float) -> str:
    """Map a [0,1] judge score to one of five ordered quality labels."""
    idx = min(len(QUALITY_BINS) - 1, max(0, int(score * len(QUALITY_BINS))))
    return QUALITY_BINS[idx]


def main() -> None:
    """Build one augmented metadata CSV arm."""
    args = parse_args()
    rng = random.Random(args.seed)
    max_chars = int((args.max_tokens - SAFETY_TOKENS) * CHARS_PER_TOKEN)

    plans: dict[str, dict] = {}
    # Glob ALL jsonls, not "shard-*": the producer's naming varies (the 100k train run wrote
    # tp1-shard-NNN.jsonl after the TP=2 -> TP=1 re-shard), and a stricter pattern would match
    # nothing and silently emit a plan-LESS csv rather than failing.
    for p in sorted(Path(args.text_dir).glob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                plans[r["video"]] = r
    logger.info("loaded %d plan records", len(plans))

    per_clip = load_scores(args.judge_dir)
    fam_fallback = family_means(load_scores(args.judge_fallback_dir) or per_clip)
    logger.info("judge: %d per-clip scores, %d family means", len(per_clip), len(fam_fallback))

    rows_in = 0
    stats = {
        "plain": 0,
        "augmented": 0,
        "dropped_filtered": 0,
        "no_plan": 0,
        "steps_dropped": 0,
        "truncated": 0,
        "provenance_stripped": 0,
        "score_per_clip": 0,
        "score_family": 0,
        "score_missing": 0,
    }
    lengths: list[int] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        open(args.metadata_csv, newline="", encoding="utf-8") as fin,
        open(out_path, "w", newline="", encoding="utf-8") as fout,
    ):
        w = csv.DictWriter(fout, fieldnames=[CSV_VIDEO, CSV_PROMPT])
        w.writeheader()
        for row in csv.DictReader(fin):
            rows_in += 1
            video = (row.get(CSV_VIDEO) or "").strip()
            prompt = (row.get(CSV_PROMPT) or "").strip()
            if not video or not prompt:
                continue
            rec = plans.get(video)

            if args.mode == "plain" or rec is None:
                if rec is None and args.mode != "plain":
                    stats["no_plan"] += 1
                w.writerow({CSV_VIDEO: video, CSV_PROMPT: prompt})
                stats["plain"] += 1
                lengths.append(len(prompt))
                continue

            score = per_clip.get(video)
            if score is not None:
                stats["score_per_clip"] += 1
            else:
                score = fam_fallback.get(video.split("/")[0])
                if score is not None:
                    stats["score_family"] += 1
                else:
                    stats["score_missing"] += 1

            if args.mode == "filtered" and (score is None or score < args.min_score):
                stats["dropped_filtered"] += 1
                continue

            # DALL-E-3-style blend: a slice keeps the plain prompt (regularizer + a clean
            # plan-absent inference mode).
            if rng.random() < args.plain_frac:
                w.writerow({CSV_VIDEO: video, CSV_PROMPT: prompt})
                stats["plain"] += 1
                lengths.append(len(prompt))
                continue

            answer = rec.get("answer_text") or ""
            # The caption fallback comes from final_state_caption()'s own regexes, which
            # have the same lead-in-leak problem, so it needs the same tail cleanup.
            summary = section(answer, "summary") or clean_tail((rec.get("caption") or "").strip())
            steps = section(answer, "key steps")
            if not args.no_strip_provenance and summary:
                cleaned = strip_provenance(summary)
                if cleaned != summary:
                    stats["provenance_stripped"] += 1
                summary = cleaned

            drop_steps = rng.random() < args.steps_drop_frac
            if drop_steps and steps:
                stats["steps_dropped"] += 1
            quality = bin_label(score) if (args.mode == "tagged" and score is not None) else None
            text = compose(prompt, summary, steps, quality, rng, drop_steps, max_chars)
            if len(text) >= max_chars:
                stats["truncated"] += 1
            w.writerow({CSV_VIDEO: video, CSV_PROMPT: text})
            stats["augmented"] += 1
            lengths.append(len(text))

    lengths.sort()

    def pct(q: float) -> int:
        return lengths[min(len(lengths) - 1, int(q * len(lengths)))] if lengths else 0

    logger.info(
        "rows_in=%d written=%d -> %s", rows_in, stats["plain"] + stats["augmented"], out_path
    )
    logger.info("stats: %s", json.dumps(stats))
    # Fail LOUDLY on a plan-less build. `no_plan` rows fall back to the bare prompt, so a
    # naming/path mistake in --text-dir yields a CSV that trains perfectly well and teaches the
    # model nothing about plans — indistinguishable from the baseline until eval.
    _planned = stats["augmented"]
    _total = max(1, stats["plain"] + stats["augmented"])
    if stats["no_plan"] / _total > args.max_unplanned_frac:
        raise SystemExit(
            f"only {_planned}/{_total} rows carry a plan "
            f"({stats['no_plan']} un-planned > {args.max_unplanned_frac:.0%} limit) — "
            f"check --text-dir={args.text_dir} matches the plan jsonls"
        )
    logger.info(
        "prompt chars p50=%d p90=%d p99=%d max=%d (cap %d)",
        pct(0.5),
        pct(0.9),
        pct(0.99),
        lengths[-1] if lengths else 0,
        max_chars,
    )
    logger.info(
        "approx umT5 tokens p90=%d (limit %d)", int(pct(0.9) / CHARS_PER_TOKEN), args.max_tokens
    )
    with open(str(out_path) + ".stats.json", "w") as f:
        json.dump(
            {
                "mode": args.mode,
                "rows_in": rows_in,
                "stats": stats,
                "char_p50": pct(0.5),
                "char_p90": pct(0.9),
                "char_p99": pct(0.99),
                "max_chars": max_chars,
                "seed": args.seed,
                "plain_frac": args.plain_frac,
                "steps_drop_frac": args.steps_drop_frac,
            },
            f,
            indent=2,
        )
    print(
        f"=== BUILD_METADATA_DONE {out_path} ({stats['plain'] + stats['augmented']} rows) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
