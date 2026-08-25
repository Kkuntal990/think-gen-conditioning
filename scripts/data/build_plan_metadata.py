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
import sys
from collections.abc import Callable
from pathlib import Path

# The perception section labels and their header matcher live in conditioning.py, which is
# the single source of truth for the VLM side. Importing rather than re-deriving them is
# deliberate: a duplicated regex here already drifted from the extraction prompt once.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from think_gen.conditioning import (  # noqa: E402  (needs the sys.path line above)
    PERCEPTION_SECTION_NAMES,
    perception_header_match,
)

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
# PERCEPTION text describes the FIRST frame, so it needs its own lead-ins. Every entry in
# SUMMARY_LEADS asserts the END state ("The video ends with", "By the end,", "Outcome:"),
# and running perception text through them told Wan the clip FINISHES in the state it
# actually STARTS in -- i.e. that nothing changes -- on 100% of augmented rows across all
# 100 families. Verified on real smoke output before this existed: the composed prompt read
# "The clip finishes with SCENE: The scene is a plain light gray background...". That would
# have trained the arm to hold still and we would have read it as "perception does not help".
PERCEPTION_LEADS = (
    "The clip opens with",
    "At the start,",
    "Initially,",
    "The first frame shows",
    "Opening state:",
    "It begins with",
)
# Sections the length-variety dropout may remove. SCENE and INVENTORY are the symbol table
# -- counts and discrete identities -- which is the entire reason this arm exists, so they
# are never dropped.
PERCEPTION_DROPPABLE = ("layout", "symbols")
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
    p.add_argument(
        "--text-variant",
        default="auto",
        choices=["auto", "plan", "perception"],
        help="composition recipe. 'auto' (default) reads it from the extraction "
        "manifest-*.json and fails rather than guessing: perception text describes the "
        "FIRST frame and plan text the LAST, so the wrong recipe inverts the signal.",
    )
    p.add_argument(
        "--tokenizer",
        default="",
        help="LOCAL dir of the google/umt5-xxl tokenizer Wan loads. REQUIRED for the "
        "perception recipe: the character proxy assumes >=3.3 chars/token and the densest "
        "families measure 2.88, so it does not bound the 512-token budget and umT5 "
        "truncates silently.",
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


def split_perception_sections(answer: str) -> list[tuple[str, str]]:
    """Split perception text into ``(section_name, full_text_including_label)`` pairs.

    Uses the SAME header matcher the extraction prompt and the token-budget gate use
    (``think_gen.conditioning.perception_header_match``) so a lead-in the model emits
    ("Then, the **LAYOUT**:") cannot be recognised by one and missed by another.

    Args:
        answer: The model's perception answer.

    Returns:
        Pairs in emission order. Empty if no section header is found at all.
    """
    hits: list[tuple[int, str]] = []
    for name in PERCEPTION_SECTION_NAMES:
        m = perception_header_match(answer, name)
        if m is not None:
            hits.append((m.start(), name))
    hits.sort()
    out: list[tuple[str, str]] = []
    for i, (start, name) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(answer)
        chunk = answer[start:end].strip()
        if chunk:
            out.append((name, chunk))
    return out


def fit_to_token_budget(
    head: str,
    units: list[str],
    count_tokens: Callable[[str], int],
    max_tokens: int,
) -> str:
    """Trim ``units`` from the tail until ``head + units`` fits ``max_tokens`` EXACTLY.

    Drops a whole trailing section before cutting inside one, so what is lost is a
    coherent block rather than half a sentence.

    Args:
        head: Text that is never trimmed (the task prompt plus the lead-in).
        units: Body blocks in emission order.
        count_tokens: Exact tokenizer callable.
        max_tokens: Hard umT5 budget.

    Returns:
        The largest prefix that fits.
    """
    kept = list(units)
    while kept:
        cand = head + "\n".join(kept)
        if count_tokens(cand) <= max_tokens:
            return cand.strip().rstrip(" ,;")
        last = kept[-1]
        cut = last.rfind(". ")
        if cut > 40:
            kept[-1] = last[: cut + 1]
            continue
        kept.pop()
    return head.strip().rstrip(" ,;")


def compose_perception(
    prompt: str,
    answer: str,
    rng: random.Random,
    drop_frac: float,
    max_chars: int,
    count_tokens: Callable[[str], int] | None = None,
    max_tokens: int = TEXT_LEN_TOKENS,
) -> str:
    """Render the perception-augmented prompt: task first, then the FIRST-frame description.

    Args:
        prompt: The original VBVR task prompt (never truncated).
        answer: The model's perception text (SCENE / LAYOUT / SYMBOLS / INVENTORY).
        rng: Seeded RNG for lead-in and length variety.
        drop_frac: Probability of dropping one droppable section for length variety.
        max_chars: Character budget, used only as a first pass when ``count_tokens`` is None.
        count_tokens: Exact tokenizer callable. When given, the TOKEN budget is authoritative
            and the character cap is ignored — see the note below.
        max_tokens: Hard umT5 budget.

    Returns:
        The composed prompt string, within budget.
    """
    sections = split_perception_sections(answer)
    if not sections:
        # No parseable header: keep the text whole rather than silently emitting a plain
        # row. A malformed answer is still a first-frame description.
        blocks = [answer.strip()]
    else:
        keep = list(sections)
        if drop_frac > 0 and rng.random() < drop_frac:
            droppable = [i for i, (n, _) in enumerate(keep) if n in PERCEPTION_DROPPABLE]
            if droppable:
                keep.pop(rng.choice(droppable))
        blocks = [text for _, text in keep]
    body = "\n".join(blocks)
    if not body:
        return prompt.strip()
    # NEWLINE, not a space, after the lead. The section-header matcher is line-anchored, so
    # an inline "... The first frame shows SCENE: ..." hides SCENE from token_budget_check:
    # it reported section presence scene=0 on a composed CSV where every row had one, which
    # would mis-attribute the lost section if the budget were ever exceeded. Costs ~1 token
    # and the body already uses newlines between sections.
    head = f"{prompt.strip()} {rng.choice(PERCEPTION_LEADS)}\n"
    text = f"{head}{_decap(body)}"

    # THE TOKEN BUDGET IS AUTHORITATIVE WHEN WE CAN COUNT, and for perception text the
    # character proxy is measurably UNSAFE. CHARS_PER_TOKEN=3.3 assumes >=3.3 chars/token;
    # measured across all 100 families on real composed prompts, the densest are
    # G-163 at 2.88 and G-27 at 2.98. At 2.88 a prompt sitting on the 1584-char cap is 550
    # tokens -- 38 over budget, and umT5 truncates SILENTLY. Nothing overflowed in the smoke
    # only because those dense families happen to be short; G-27 was already within 69 tokens
    # of the cap on 2 samples, and the real run has 1000 per family.
    if count_tokens is not None:
        blocks_decap = _decap(body).split("\n")
        if count_tokens(text) <= max_tokens:
            return text
        return fit_to_token_budget(head, blocks_decap, count_tokens, max_tokens)

    if len(text) <= max_chars:
        return text
    # Over budget: trim from the TAIL at a section boundary so a whole section is lost
    # rather than half a sentence. Falls back to a sentence cut inside the last section.
    # (`head` is reused from above so the lead-in cannot change between the fit check and
    # the trim -- re-rolling it here would emit a different, longer lead than was measured.)
    if len(head) >= max_chars:
        return prompt.strip()[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;")
    room = max_chars - len(head)
    tail = _decap(body)[:room]
    cut = max(tail.rfind("\n"), tail.rfind(". "))
    if cut > 40:
        tail = tail[: cut + 1]
    else:
        tail = tail.rsplit(" ", 1)[0]
    return f"{head}{tail}".strip().rstrip(" ,;")


def load_token_counter(tokenizer_dir: str) -> Callable[[str], int] | None:
    """Build an exact umT5 token counter from a LOCAL tokenizer directory.

    Args:
        tokenizer_dir: Local ``google/umt5-xxl`` directory, or "" to skip.

    Returns:
        A callable returning the token count, or None when no directory was given.

    Raises:
        ValueError: If a directory was given but the tokenizer could not be loaded. A
            silent fallback to the character proxy is exactly the failure this guards.
    """
    if not tokenizer_dir:
        return None
    try:
        from transformers import AutoTokenizer  # imported lazily: CPU job, optional dep
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ValueError(
            f"--tokenizer {tokenizer_dir} was given but transformers is not installed. "
            "Refusing to fall back to the character estimate."
        ) from exc
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    logger.info("exact umT5 tokenizer loaded from %s", tokenizer_dir)

    def _count(text: str) -> int:
        return len(tok(text).input_ids)

    return _count


def detect_text_variant(text_dir: str) -> str:
    """Read the extraction manifests and return the single variant they agree on.

    Provenance mixups have manufactured false findings on this project twice, so a
    disagreement or a missing manifest is a hard failure, never a default.

    Args:
        text_dir: Directory of ``*.jsonl`` shards written by generate_plan_text.py.

    Returns:
        The variant string recorded by the extractor (e.g. ``perception``).

    Raises:
        ValueError: If no manifest is found or the shards disagree.
    """
    variants: set[str] = set()
    for p in sorted(Path(text_dir).glob("manifest-*.json")):
        try:
            variants.add(str(json.loads(p.read_text(encoding="utf-8")).get("variant") or ""))
        except Exception:  # noqa: BLE001 - a corrupt manifest is a disagreement
            variants.add("<unreadable>")
    variants.discard("")
    if not variants:
        raise ValueError(
            f"no readable manifest-*.json under {text_dir} — refusing to guess the prompt "
            f"variant. The composition recipe differs per variant (perception describes the "
            f"FIRST frame, endstate the LAST), so guessing wrong inverts the training signal."
        )
    if len(variants) > 1:
        raise ValueError(f"{text_dir} mixes prompt variants {sorted(variants)} — refusing to build")
    return variants.pop()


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

    variant = args.text_variant
    if variant == "auto":
        variant = detect_text_variant(args.text_dir)
    is_perception = variant == "perception"
    logger.info("text variant: %s (recipe=%s)", variant, "perception" if is_perception else "plan")

    count_tokens = load_token_counter(args.tokenizer)
    if is_perception and count_tokens is None:
        raise ValueError(
            "--tokenizer is REQUIRED for the perception recipe. The character proxy assumes "
            f">={CHARS_PER_TOKEN} chars/token; measured across all 100 families the densest "
            "composed prompts are 2.88 (G-163) and 2.98 (G-27), so the char cap does NOT "
            "bound the 512-token budget -- and umT5 truncates silently. Point --tokenizer at "
            "the local google/umt5-xxl dir Wan loads."
        )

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

            if is_perception:
                # NOT the plan path. `section(answer, "summary")` finds nothing in
                # perception text, so the old code fell through to the caption fallback --
                # which for this variant is the whole answer -- and then framed it with a
                # SUMMARY_LEAD asserting the END state. See PERCEPTION_LEADS.
                text = compose_perception(
                    prompt,
                    answer,
                    rng,
                    args.steps_drop_frac,
                    max_chars,
                    count_tokens=count_tokens,
                    max_tokens=args.max_tokens,
                )
                if len(text) >= max_chars:
                    stats["truncated"] += 1
                w.writerow({CSV_VIDEO: video, CSV_PROMPT: text})
                stats["augmented"] += 1
                lengths.append(len(text))
                continue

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
