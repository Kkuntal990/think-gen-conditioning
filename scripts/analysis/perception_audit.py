#!/usr/bin/env python
"""Classical-CV GROUND TRUTH for the perception-conditioning signal (CPU-only, no VLM).

Why this exists. Every quality judgement we have made about the conditioning text so far
was inferred DOWNSTREAM — through VBVR-Bench scores, or through a VLM judge that the
2026-08-02 oracle positive control proved unreliable (it scores hand-verified-perfect
captions 0.0; its ceiling is ~0.72, not 1.0). So we have never been able to say "the VLM
asserted five red squares and there are in fact three". This script supplies the missing
term: for the SYNTHETIC renders VBVR ships (flat fills, hard edges, a handful of source
colours), the object count and the colour palette of a first frame are recoverable by
classical CV, deterministically, with no learned component and nothing to be unreliable
about. That gives the perception arm (BindWeave 2510.00438 / ELLA 2403.05135 — bind the
task's nouns to what is actually visible) a check that does not route through a model.

*** THE FLAT-COLOUR ASSUMPTION IS AN ASSUMPTION. *** It was stated by the project owner and
has NOT been verified against real VBVR frames (see "What still needs validating" at the
bottom of this docstring). A tool that silently reports "7 objects" on a photographic or
gradient-shaded frame would be worse than no tool at all — it would manufacture ground
truth. So every audit carries a ``valid`` flag plus machine-readable ``reasons``, and the
gates below are tuned to REFUSE rather than to assert. Read ``valid`` before reading counts.

Pipeline (each step's rationale is on its constant or function):

    quantise -> candidate palette by AREA MASS -> merge bins -> assign pixels within a
    radius -> refit palette colours to per-channel medians -> reject anti-alias artefacts
    -> connected components per non-background colour -> validity gates

Anti-aliasing is handled by CONSTRUCTION, not by a cleanup pass; see ``ANTI-ALIASING`` in
:func:`audit_frame`. The one-sentence version: palette membership is earned by *large flat
area*, and blend pixels are thin, so a blend can never mint a colour; pixels too far from
every palette entry stay UNASSIGNED rather than being forced into one.

Usage (CPU, laptop or the cheap monitor pod — never a GPU pod):

    # a bench-shaped tree of shipped PNGs (no video decode, PIL only)
    python perception_audit.py --frames-dir /outputs/vbvr-bench --out audit.jsonl

    # or a video,prompt CSV; frame 0 of each clip via the repo's canonical decoder
    python perception_audit.py --metadata-csv /outputs/vbvr-bench/bench_metadata.csv \
        --base-path /outputs/vbvr-bench --out audit.jsonl --workers 8 --limit 50

    # join the VLM's asserted counts and score agreement
    python perception_audit.py --frames-dir /outputs/vbvr-bench --out audit.jsonl \
        --asserted-jsonl perception_counts.jsonl

What still needs validating on REAL VBVR frames (do this before trusting any number):
  1. What fraction of the 500 bench clips come back ``valid``. If it is low, the gates are
     mis-tuned, not the frames — MIN_FLAT_COVERAGE and EDGE_GRAD_THRESH are the suspects.
     (Codec noise was PRE-tested on synthetic frames and is not the threat it looked like:
     libx264 yuv420p at crf 18/23/28 left counts exact, ``flat_coverage`` ≥ 0.9999 and
     ``edge_density`` ≤ 0.020. Untested: the real generators' line art, glyphs and gridlines.)
  2. Whether audited counts match a hand-count on a stratified sample of ~20 clips. The
     failure modes to look for are listed on :class:`PerceptionAudit`.
  3. Whether the 11 basic colour terms survive contact with the generators' palettes, and
     how often the auditor and the VLM disagree on the NAME of a colour they both saw.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CSV_VIDEO = "video"
CSV_PROMPT = "prompt"
GT_SUFFIX = "/ground_truth.mp4"


# --------------------------------------------------------------------------- #
# Quantisation + palette constants
# --------------------------------------------------------------------------- #
# UNIFORM BIT-DEPTH quantisation, not k-means. k-means invents cluster centres, is
# seed-dependent (so two runs can disagree about "ground truth"), needs k chosen in
# advance, and is ~100x slower. A synthetic render uses a small set of EXACT RGB
# constants, so its colour histogram is a set of sharp spikes; all a quantiser has to do
# is merge each spike with the ±1..2 codec/PNG-gamma jitter around it. A fixed uniform
# grid does that, is deterministic, and — crucially — cannot relocate a mode.
QUANT_BITS = 5  # keep the top 5 bits/channel -> 32 levels/channel, 8-wide bins
# Area floor for a quantised bin to be a PALETTE CANDIDATE, as a fraction of the frame.
# This is the load-bearing anti-aliasing defence: an edge blend is a 1-2 px halo, so its
# mass is O(perimeter) while a real object's is O(area). 0.1% of a 640x480 frame is 307
# px = a 17x17 square; smaller than that is not a countable object in VBVR.
PALETTE_MIN_SHARE = 1e-3
# Two bins are the same source colour if within this L-inf distance (0..255). Bin width is
# 2^(8-QUANT_BITS) = 8, so a true colour straddling a bin boundary lands in bins 8 apart;
# 12 merges those and still separates real palette entries (synthetic palettes are tens of
# levels apart — even #f0f0f0 vs #ffffff is 15).
PALETTE_MERGE_DIST = 12
# A pixel farther than this (L-inf, 0..255) from EVERY palette entry is left UNASSIGNED.
# Distances here are in RGB, not Lab, on purpose: compositing and anti-aliasing are linear
# in the stored RGB values, so RGB is the space the artefacts actually live in.
ASSIGN_MAX_DIST = 24


# --------------------------------------------------------------------------- #
# Anti-alias / thin-structure rejection
# --------------------------------------------------------------------------- #
# Rule AA-1 (thin structure). Fraction of a colour's mask that survives a 1-px erosion
# with a 4-neighbour cross element. A colour with no interior anywhere in the frame is a
# hairline: an anti-alias sub-ring, a 1-2 px gridline, a glyph stroke. 0.15 means "at least
# ~3 px thick over at least 15% of its mass" (a 3-px band keeps its middle row = 1/3).
# KNOWN COST, accepted deliberately: 1-px gridlines and text strokes are dropped from the
# palette. They are not countable objects, and the alternative (keeping them) shatters into
# hundreds of components and destroys the count.
MIN_EROSION_SURVIVAL = 0.15
# Rule AA-2 (blend colinearity). A wide soft edge / drop shadow survives AA-1, so a second
# rule catches it: a colour that lies on the RGB segment between two LARGER-area entries is
# a blend of them. Residual is the Euclidean distance (0..255) from that segment.
BLEND_MAX_RESIDUAL = 10.0
# ...but only at INTERIOR mixing fractions. Near t=0 or t=1 the candidate is essentially an
# endpoint colour, which PALETTE_MERGE_DIST already handles, and rejecting there would risk
# deleting a genuine near-neighbour colour.
BLEND_T_MARGIN = 0.12
# ...and only if it is still band-like. A genuine purple square between a red and a blue
# object is exactly colinear, so colinearity ALONE would delete it. A solid region erodes to
# ~0.85; a 3-px soft band to ~0.33. 0.60 separates them.
BLEND_EROSION_SURVIVAL = 0.60


# --------------------------------------------------------------------------- #
# Connected-component constants
# --------------------------------------------------------------------------- #
# Absolute speck floor. Below ~24 px a blob is codec ringing, a dither crumb, or the corner
# of an anti-alias halo that squeaked inside ASSIGN_MAX_DIST — never a VBVR object.
MIN_AREA_PX = 24
# ...plus a resolution-relative floor, because the bench is heterogeneous (640x480 .. 1024^2)
# and a fixed pixel count means different things at each. 5e-5 = 52 px at 1024^2, 15 at
# 640x480; the effective threshold is max(MIN_AREA_PX, MIN_AREA_FRAC * H * W).
MIN_AREA_FRAC = 5e-5
# 8-connectivity: diagonally touching cells of one colour are one object. VBVR boards are
# axis-aligned grids, so 4-connectivity would split a diagonally-drawn path into beads.
CONNECTIVITY = 8


# --------------------------------------------------------------------------- #
# Validity gates — every one of these makes the auditor REFUSE, never guess
# --------------------------------------------------------------------------- #
# A flat-shaded render has a small palette. The generators are matplotlib/PIL-class drawing
# code; 24 distinct large-area colours is already generous for a board + pieces + labels.
# A photograph or a smooth shading pass blows straight past it.
MAX_PALETTE_COLORS = 24
# Lower bound on the palette. Below 2 there is a background and nothing else, so the frame
# carries no object evidence at all — a blank canvas or a failed decode. Added with the
# FATAL-2 fix: every gate here used to be one-sided (complaining only about excess), which
# made emptiness the highest-confidence state the tool could report.
MIN_PALETTE_COLORS = 2
# Lower bound on edge density. A smooth gradient never clears EDGE_GRAD_THRESH per pixel, so
# it lands at ~0.0000 — a one-sided "edges below MAX" test reads that as pristine. A real
# flat render with objects in it always has hard boundaries; 0.001 of a 640x480 frame is
# ~307 edge pixels, i.e. roughly one 77x77 square's perimeter.
MIN_EDGE_DENSITY = 1e-3
# Ratio of pre-merge candidate bins to final palette entries above which the frame is
# treated as shaded. A synthetic render's candidates collapse ~1:1 (a couple of bins per
# source colour); a shaded/photographic frame produces a long tail of bins that all merge
# away — the measured sky-gradient case was 15 candidates -> 3 entries.
MAX_CANDIDATE_PALETTE_RATIO = 3.0
# Comfort bands for the LOWER-side confidence margins (see _apply_validity_gates). These
# say how far above a refusal FLOOR a frame must sit before that gate stops being the
# thing limiting its confidence — they are not thresholds and never cause a refusal.
PALETTE_COMFORT_ENTRIES = 2.0  # background + two object colours is already comfortable
COMFORT_EDGE_DENSITY = 0.01  # ~one mid-size object's perimeter on a 640x480 frame
# Confidence ceiling for a frame whose 4- and 8-connectivity counts disagree. Not a refusal:
# the palette is still sound and the true count is bracketed between the two, but the point
# estimate must never look as trustworthy as an unambiguous frame's.
AMBIGUOUS_COUNT_CONFIDENCE = 0.4
# Fraction of pixels assignable to some palette entry within ASSIGN_MAX_DIST. Flat render
# with anti-aliasing: 0.95-0.99 (halos are thin). Photograph: low. Uniform noise: ~0.
# 0.85 rather than 0.95 buys tolerance for text-heavy frames, whose glyph strokes are mostly
# blend pixels. THIS IS THE #1 CONSTANT TO RE-TUNE once real frames have been measured.
MIN_FLAT_COVERAGE = 0.85
# Fraction of pixels with a large local gradient. Flat render: only object boundaries, a few
# percent. Texture/noise/foliage: most of the frame.
MAX_EDGE_DENSITY = 0.15
# A neighbour difference above this (max over channels, 0..255) counts as an edge. 12 is
# comfortably above mp4 chroma-subsampling ringing (±1..4) and far below any real boundary
# in a flat render (tens to hundreds).
EDGE_GRAD_THRESH = 12
# The background must actually dominate. If no colour holds 15% of the frame there is no
# flat background to subtract, and "object" is not well defined.
MIN_BACKGROUND_SHARE = 0.15
# A mask that shatters into hundreds of components is texture, not objects.
MAX_TOTAL_OBJECTS = 200
# CONTINUUM gate. A gradient defeats every gate above: uniform quantisation slices it into
# evenly spaced bands, each band is wide (so it survives erosion) and each is big enough to
# be a candidate, so it masquerades as a legitimate multi-colour palette. Its tell is that
# the bands are MUTUALLY NEAR — spacing ~= PALETTE_MERGE_DIST + bin width — whereas a
# designed palette is spread out. So: count palette entries that have a neighbour within
# PALETTE_CHAIN_DIST; if most of the palette is chained, it is a discretised continuum.
PALETTE_CHAIN_DIST = 24
MAX_CHAINED_PALETTE_FRAC = 0.5
# ...but only once the palette is big enough for "most" to mean anything. With 2-3 entries a
# single legitimately-close pair (light grey gridlines on white) would trip the gate.
CHAIN_GATE_MIN_PALETTE = 4


# --------------------------------------------------------------------------- #
# Colour naming
# --------------------------------------------------------------------------- #
# The 11 BASIC COLOUR TERMS of Berlin & Kay (1969) — the cross-linguistically stable set,
# and (not coincidentally) the words a VLM reaches for when it says "three red squares".
# Naming is the only place the audit has to meet the VLM's vocabulary, so it is deliberately
# COARSE: a finer taxonomy would make term disagreement ("teal" vs "cyan" vs "blue") the
# dominant term in every agreement metric and hide the thing we actually want to measure,
# which is COUNT accuracy.
#
# Multiple anchors per term because one anchor mis-names whole regions of the cube (a single
# (255,0,0) anchor sends dark red to brown). Distance is DeltaE76 in CIELAB, not RGB
# Euclidean: RGB distance is perceptually wrong exactly where naming is decided (dark and
# saturated colours), whereas assignment above stays in RGB because that is where
# compositing happens. Two spaces, two jobs, both stated.
BASIC_COLOR_ANCHORS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "black": ((0, 0, 0), (32, 32, 32)),
    "white": ((255, 255, 255), (245, 245, 245)),
    "grey": ((128, 128, 128), (192, 192, 192), (64, 64, 64)),
    "red": ((255, 0, 0), (139, 0, 0), (220, 20, 60)),
    "green": ((0, 128, 0), (0, 255, 0), (34, 139, 34)),
    "blue": ((0, 0, 255), (0, 0, 139), (0, 191, 255), (0, 255, 255)),
    "yellow": ((255, 255, 0), (255, 215, 0)),
    "orange": ((255, 165, 0), (255, 140, 0)),
    "purple": ((128, 0, 128), (148, 0, 211), (255, 0, 255)),
    "pink": ((255, 192, 203), (255, 105, 180)),
    "brown": ((139, 69, 19), (160, 82, 45), (210, 180, 140)),
}
# Words a VLM uses that must collapse onto the same 11 terms the auditor uses, or the
# agreement metric measures vocabulary, not perception. Kept in sync with the anchors above
# (e.g. cyan is a "blue" anchor AND a "blue" alias, so both sides land in the same bucket).
COLOR_ALIASES: dict[str, str] = {
    "gray": "grey",
    "silver": "grey",
    "grey": "grey",
    "violet": "purple",
    "magenta": "purple",
    "cyan": "blue",
    "teal": "blue",
    "turquoise": "blue",
    "navy": "blue",
    "gold": "yellow",
    "tan": "brown",
    "beige": "brown",
    "lime": "green",
    "olive": "green",
    "maroon": "red",
    "crimson": "red",
    "scarlet": "red",
}


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class ColorStat:
    """One palette entry and what it contains.

    Attributes:
        hex: ``#rrggbb`` of the entry's refitted colour (the per-channel median of the
            pixels assigned to it, so a flat render reports its EXACT source RGB).
        rgb: The same colour as an ``(r, g, b)`` triple.
        name: Nearest basic colour term (Berlin & Kay), by DeltaE76 in CIELAB.
        pixels: Number of pixels assigned to this entry.
        share: ``pixels`` as a fraction of the frame.
        is_background: Whether this is the dominant (background) entry.
        n_objects: Connected components of this colour above the area floor, at
            CONNECTIVITY (8). Always 0 for the background entry — background is
            subtracted, never counted.
        n_objects_c4: The same count at 4-connectivity. Together with ``n_objects`` this
            BRACKETS the true count: 8 merges corner-touching pieces, 4 splits a
            diagonally-drawn path. Disagreement means the count is ambiguous for this
            colour, which no other statistic reveals.
        erosion_survival: Fraction of the mask surviving a 1-px cross erosion; the
            thin-structure statistic that Rule AA-1 gates on. Kept for auditing.
    """

    hex: str
    rgb: tuple[int, int, int]
    name: str
    pixels: int
    share: float
    is_background: bool
    n_objects: int
    erosion_survival: float
    # 4-connectivity count for the same mask (FATAL-1 bracket). Defaulted so existing
    # construction sites and fixtures stay valid; audit_frame always supplies it.
    n_objects_c4: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the JSONL record."""
        return asdict(self)


@dataclass
class PerceptionAudit:
    """Classical-CV read of one first frame, with an explicit refusal flag.

    READ ``valid`` FIRST. When it is False the counts are diagnostics, not ground truth,
    and must never be fed to an agreement metric or quoted as a fact about the frame.

    *** COUNTS ARE A BRACKETED DIAGNOSTIC, NOT GROUND TRUTH. THE PALETTE IS THE SOUND PART. ***
    The adversarial review (2026-08-17) established that connected components CANNOT
    separate two same-coloured objects that touch, and that on a grid/board — the modal
    VBVR layout — that is the common case, not the tail. ``n_objects``/``n_objects_c4``
    therefore bracket the truth rather than determining it, and ``counts_ambiguous`` marks
    the frames where even the bracket is open. Two abutting squares merge under BOTH
    connectivities, so a closed bracket is NOT a guarantee. Use counts for triage and for
    catching gross VLM errors; take per-family count TRUTH from the clips shipping
    ``metadata.json``, plus a hand-count calibration on a stratified sample. Colour
    PRESENCE (the palette) survived review and is usable everywhere.

    Known failure modes, all of which produce a WRONG count while ``valid`` may stay True
    (these are what the real-frame validation has to look for):
      * An object drawn in the background colour is invisible to a background subtraction.
      * Two same-coloured objects that share an EDGE merge into one component under every
        connectivity — undetectable here (see the xfail regression in the test module).
        Corner-touching pairs ARE detected, via the 4-vs-8 bracket.
      * One object split by an occluder in front of it is counted twice.
      * A multi-coloured object (a piece with a coloured border, a labelled tile) is counted
        once per colour it contains.
      * A gradient-shaded ("specular") object splits into a core plus a rim.
      * Colours occupying < MIN_AREA_FRAC of the frame are dropped as specks, and thin
        genuine objects (hollow rings, 2 px bars) are dropped by the AA-1 erosion rule.
      * "Background" is the LARGEST colour, not the background: a board covering most of the
        frame becomes the background and the margin around it is counted as an object.

    Attributes:
        clip: Clip identifier (``<split>/<task>/<idx>`` for bench-shaped inputs).
        width: Frame width in pixels.
        height: Frame height in pixels.
        palette: Every surviving palette entry, largest first.
        background_hex: ``#rrggbb`` of the background entry, empty if the palette is empty.
        background_name: Basic colour term of the background entry.
        background_share: Background's fraction of the frame.
        counts_by_color: Object count keyed by ``#rrggbb``, background excluded. Do NOT
            join these keys across clips: the H.264 YUV round trip shifts a recovered colour
            by 1-2 levels per channel (measured: #d62728 comes back as #d42626 from an mp4,
            exactly from the PNG), so the hex is per-frame evidence and ``counts_by_name``
            is the stable cross-clip key.
        counts_by_name: Object count keyed by basic colour term (entries sharing a term are
            summed) — the form the VLM's assertions can be compared against.
        total_objects: Sum of ``counts_by_name``.
        flat_coverage: Fraction of pixels assigned to some palette entry.
        edge_density: Fraction of pixels with a local gradient above EDGE_GRAD_THRESH.
        n_candidate_colors: Quantised bins that cleared PALETTE_MIN_SHARE, before merging
            and anti-alias rejection. A large value with a small final palette means the
            frame is shaded, and is worth inspecting even when the gates pass.
        min_area_px: The area floor actually used for this frame's resolution.
        valid: Whether the flat-colour assumption held. False ⇒ no ground truth here.
        confidence: Worst-gate margin in [0, 1]. A MONOTONE MARGIN, NOT a calibrated
            probability — it is 0 whenever ``valid`` is False and says only how far the
            frame is from the nearest refusal boundary.
        reasons: Machine-readable slugs for every gate that failed.
    """

    clip: str
    width: int
    height: int
    palette: list[ColorStat] = field(default_factory=list)
    background_hex: str = ""
    background_name: str = ""
    background_share: float = 0.0
    counts_by_color: dict[str, int] = field(default_factory=dict)
    counts_by_name: dict[str, int] = field(default_factory=dict)
    counts_by_name_c4: dict[str, int] = field(default_factory=dict)
    total_objects: int = 0
    total_objects_c4: int = 0
    counts_ambiguous: bool = False
    flat_coverage: float = 0.0
    edge_density: float = 0.0
    n_candidate_colors: int = 0
    min_area_px: int = 0
    valid: bool = False
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the whole audit (nested :class:`ColorStat`s included)."""
        return asdict(self)


@dataclass
class ClipAgreement:
    """Agreement between the auditor's counts and the VLM's asserted counts, one clip.

    Attributes:
        clip: Clip identifier.
        audited_total: Auditor's total object count.
        asserted_total: VLM's total object count.
        total_exact_match: Whether the two totals are equal.
        total_abs_error: ``|audited_total - asserted_total|``.
        per_color_mae: Mean absolute count error over the UNION of colour terms, so a
            hallucinated colour costs its full asserted count and a missed colour costs its
            full audited count. Restricting to shared terms would reward silence.
        palette_jaccard: ``|A ∩ B| / |A ∪ B|`` over colour-term sets (1.0 when both are
            empty — two agreeing empty palettes are agreement, not a divide-by-zero).
        n_shared_colors: ``|A ∩ B|``.
        audit_only_colors: Terms the auditor saw and the VLM did not (misses).
        asserted_only_colors: Terms the VLM asserted and the auditor did not (likely
            hallucinations — or a naming disagreement, which is why the terms are coarse).
        audit_valid: The audit's ``valid`` flag, carried through so aggregation can drop
            clips that have no ground truth instead of silently averaging noise.
    """

    clip: str
    audited_total: int
    asserted_total: int
    total_exact_match: bool
    total_abs_error: int
    per_color_mae: float
    palette_jaccard: float
    n_shared_colors: int
    audit_only_colors: list[str]
    asserted_only_colors: list[str]
    audit_valid: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the JSONL record."""
        return asdict(self)


@dataclass
class AgreementReport:
    """Aggregate agreement over a set of clips.

    Every mean is taken over VALID clips only: an invalid audit is not ground truth, so
    scoring the VLM against it would be scoring it against noise. ``n_clips`` vs ``n_valid``
    is therefore itself a headline number — if most clips are invalid the whole comparison
    is unsupported.

    Attributes:
        n_clips: Clips supplied.
        n_valid: Clips whose audit was valid (the denominator of every mean below).
        total_exact_match_rate: Fraction of valid clips whose totals matched exactly.
        mean_total_abs_error: Mean ``|audited - asserted|`` total over valid clips.
        mean_per_color_mae: Mean per-colour MAE over valid clips.
        mean_palette_jaccard: Mean palette Jaccard over valid clips.
    """

    n_clips: int
    n_valid: int
    total_exact_match_rate: float
    mean_total_abs_error: float
    mean_per_color_mae: float
    mean_palette_jaccard: float

    def to_dict(self) -> dict[str, Any]:
        """Serialise the aggregate report."""
        return asdict(self)


# --------------------------------------------------------------------------- #
# Low-level image helpers (pure numpy; cv2 used when present, never required)
# --------------------------------------------------------------------------- #
def _erode4(mask: np.ndarray) -> np.ndarray:
    """Erode a boolean mask with a 4-neighbour cross element (outside = False).

    Args:
        mask: ``[H, W]`` boolean mask.

    Returns:
        ``[H, W]`` boolean mask of pixels whose four neighbours are all inside the mask.
    """
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=bool)
    padded[1:-1, 1:-1] = mask
    return (
        mask
        & padded[:-2, 1:-1]  # up
        & padded[2:, 1:-1]  # down
        & padded[1:-1, :-2]  # left
        & padded[1:-1, 2:]  # right
    )


def _label_components_numpy(mask: np.ndarray, connectivity: int) -> tuple[int, np.ndarray]:
    """Label connected components with a run-based union-find (pure numpy fallback).

    Exists because ``cv2`` is not a declared dependency of this repo and is absent from the
    dev venv, while ``CLAUDE.md`` requires the test suite to stay laptop-runnable with no
    heavy deps. Semantics match ``cv2.connectedComponentsWithStats``: label 0 is background
    and foreground labels are numbered in raster order of first appearance. Scanning by ROW
    RUNS instead of by pixel keeps the Python-level loop proportional to the number of runs,
    not to H·W.

    Args:
        mask: ``[H, W]`` boolean foreground mask.
        connectivity: 4 or 8.

    Returns:
        ``(n_labels, labels)`` with ``n_labels`` counting the background label.
    """
    height, width = mask.shape
    parent: list[int] = []
    runs: list[tuple[int, int, int]] = []  # (row, start, end_exclusive)
    per_row: list[list[int]] = []

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]  # path halving
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    # A run [s, e) in row r-1 touches a run [s', e') in row r iff their column spans
    # overlap; under 8-connectivity a shared corner (e == s') counts, hence the +1.
    touch_slack = 1 if connectivity == 8 else 0
    flat = mask.astype(np.int8)
    for row in range(height):
        edges = np.diff(np.concatenate(([np.int8(0)], flat[row], [np.int8(0)])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        ids: list[int] = []
        for start, end in zip(starts, ends):
            parent.append(len(runs))
            ids.append(len(runs))
            runs.append((row, int(start), int(end)))
        per_row.append(ids)
        if row == 0:
            continue
        # Two-pointer sweep over the two rows' sorted, disjoint run lists.
        above, i, j = per_row[row - 1], 0, 0
        while i < len(above) and j < len(ids):
            _, a_start, a_end = runs[above[i]]
            _, b_start, b_end = runs[ids[j]]
            if max(a_start, b_start) < min(a_end, b_end) + touch_slack:
                union(above[i], ids[j])
            if a_end < b_end:
                i += 1
            else:
                j += 1

    remap: dict[int, int] = {}
    labels = np.zeros((height, width), dtype=np.int32)
    for run_id, (run_row, run_start, run_end) in enumerate(runs):
        root = find(run_id)
        if root not in remap:
            remap[root] = len(remap) + 1
        labels[run_row, run_start:run_end] = remap[root]
    return len(remap) + 1, labels


def label_components(
    mask: np.ndarray, connectivity: int = CONNECTIVITY
) -> tuple[int, np.ndarray, np.ndarray]:
    """Connected components of a boolean mask, with per-label stats.

    Uses ``cv2.connectedComponentsWithStats`` when OpenCV is importable and a pure-numpy
    run-based union-find otherwise; the two agree on labels 1..n-1 and on their areas.
    (The background row of ``stats`` is reported as the full frame by the fallback rather
    than the background component's own bounding box — nothing here reads it.)

    NOTE on cv2 versions: the cluster pins ``opencv-python-headless<5`` because cv2 5.x
    changed ``HoughLinesP``'s return shape and silently zeroed 25 EvalKit clips
    (``experiments.md``). ``connectedComponentsWithStats`` is stable across 4.x/5.x, but if
    a version ever drifts, ``_label_components_numpy`` is the reference implementation.

    Args:
        mask: ``[H, W]`` boolean foreground mask.
        connectivity: 4 or 8.

    Returns:
        ``(n_labels, labels, stats)`` where ``stats`` is ``[n_labels, 5]`` of
        ``(left, top, width, height, area)`` and label 0 is background.
    """
    try:
        import cv2  # noqa: PLC0415 - optional accelerator; never required
    except ImportError:
        n_labels, labels = _label_components_numpy(mask, connectivity)
    else:
        n_labels, labels = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=connectivity
        )[:2]
        labels = labels.astype(np.int32)

    height, width = mask.shape
    stats = np.zeros((n_labels, 5), dtype=np.int64)
    stats[0] = (0, 0, width, height, int(np.count_nonzero(labels == 0)))
    for label in range(1, n_labels):
        rows, cols = np.nonzero(labels == label)
        stats[label] = (
            int(cols.min()),
            int(rows.min()),
            int(cols.max() - cols.min() + 1),
            int(rows.max() - rows.min() + 1),
            int(rows.size),
        )
    return n_labels, labels, stats


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in 0..255 to CIELAB (D65 white point).

    Args:
        rgb: ``[..., 3]`` array of sRGB values in 0..255.

    Returns:
        ``[..., 3]`` array of ``(L*, a*, b*)``.
    """
    channels = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    to_xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = linear @ to_xyz.T / np.array([0.95047, 1.0, 1.08883])
    delta = 6.0 / 29.0
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4.0 / 29.0)
    return np.stack(
        [
            116.0 * f[..., 1] - 16.0,
            500.0 * (f[..., 0] - f[..., 1]),
            200.0 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def color_name(rgb: Sequence[int]) -> str:
    """Nearest basic colour term (Berlin & Kay) by DeltaE76 in CIELAB.

    Args:
        rgb: An ``(r, g, b)`` triple in 0..255.

    Returns:
        One of the 11 keys of :data:`BASIC_COLOR_ANCHORS`.
    """
    lab = srgb_to_lab(np.asarray(rgb, dtype=np.float64))
    best_name, best_dist = "", float("inf")
    for name, anchors in BASIC_COLOR_ANCHORS.items():
        dist = float(np.min(np.linalg.norm(srgb_to_lab(np.asarray(anchors)) - lab, axis=-1)))
        if dist < best_dist:
            best_name, best_dist = name, dist
    return best_name


def normalise_color_term(term: str) -> str:
    """Fold a free-text colour word onto one of the 11 basic terms.

    Args:
        term: A colour word as written by the VLM (case/whitespace insensitive).

    Returns:
        The basic term, or the lower-cased input when it is not recognised (unrecognised
        terms are kept rather than dropped so they show up as disagreement instead of
        vanishing silently).
    """
    key = term.strip().lower().replace("_", " ")
    key = key.split()[-1] if " " in key else key  # "dark blue" -> "blue"
    return COLOR_ALIASES.get(key, key)


def _to_hex(rgb: Sequence[int]) -> str:
    """Format an ``(r, g, b)`` triple as ``#rrggbb``."""
    return "#{:02x}{:02x}{:02x}".format(*(int(c) for c in rgb))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> int:
    """Pixel-count-weighted median of one channel.

    Args:
        values: ``[n]`` channel values.
        weights: ``[n]`` pixel counts.

    Returns:
        The weighted median as an int.
    """
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return int(values[order][int(np.searchsorted(cumulative, cumulative[-1] / 2.0))])


# --------------------------------------------------------------------------- #
# The audit
# --------------------------------------------------------------------------- #
def _assign_codes(code_rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Map each distinct frame colour to the nearest palette entry, or -1 if too far.

    Works over the frame's DISTINCT colours rather than its pixels: a flat render has a few
    hundred distinct colours against ~10^6 pixels, so this is the difference between a
    millisecond and a second, with identical results.

    Args:
        code_rgb: ``[n_codes, 3]`` distinct colours present in the frame.
        palette: ``[k, 3]`` palette colours.

    Returns:
        ``[n_codes]`` palette index per colour, ``-1`` where the nearest entry is farther
        than ASSIGN_MAX_DIST in L-inf.
    """
    if palette.size == 0:
        return np.full(code_rgb.shape[0], -1, dtype=np.int64)
    dist = np.abs(code_rgb[:, None, :].astype(np.int32) - palette[None, :, :].astype(np.int32))
    dist = dist.max(axis=2)  # L-inf
    nearest = dist.argmin(axis=1)
    return np.where(dist[np.arange(dist.shape[0]), nearest] <= ASSIGN_MAX_DIST, nearest, -1)


def _candidate_palette(
    code_rgb: np.ndarray, code_counts: np.ndarray, n_pixels: int
) -> tuple[np.ndarray, int]:
    """Pick candidate palette colours by quantised area mass, then merge near-duplicates.

    Args:
        code_rgb: ``[n_codes, 3]`` distinct colours present in the frame.
        code_counts: ``[n_codes]`` pixel count per distinct colour.
        n_pixels: Total pixels in the frame.

    Returns:
        ``(palette, n_candidates)`` — ``[k, 3]`` merged candidate colours, largest first,
        and how many quantised bins cleared the area floor before merging.
    """
    shift = 8 - QUANT_BITS
    half = 1 << (shift - 1)
    binned = ((code_rgb >> shift) << shift) + half  # bin centre, in 0..255
    packed = (
        (binned[:, 0].astype(np.int64) << 16)
        | (binned[:, 1].astype(np.int64) << 8)
        | binned[:, 2].astype(np.int64)
    )
    bins, inverse = np.unique(packed, return_inverse=True)
    bin_counts = np.bincount(inverse, weights=code_counts, minlength=bins.size)
    keep = np.flatnonzero(bin_counts >= PALETTE_MIN_SHARE * n_pixels)
    keep = keep[np.argsort(-bin_counts[keep], kind="stable")]

    merged: list[np.ndarray] = []
    for idx in keep:
        color = np.array(
            [(int(bins[idx]) >> 16) & 0xFF, (int(bins[idx]) >> 8) & 0xFF, int(bins[idx]) & 0xFF]
        )
        if any(np.abs(color - kept).max() <= PALETTE_MERGE_DIST for kept in merged):
            continue  # same source colour straddling a bin boundary
        merged.append(color)
    palette = np.array(merged, dtype=np.int64) if merged else np.zeros((0, 3), dtype=np.int64)
    return palette, int(keep.size)


def _is_blend(color: np.ndarray, larger: np.ndarray) -> bool:
    """Whether ``color`` lies on the RGB segment between two of the ``larger`` colours.

    Args:
        color: ``[3]`` candidate colour.
        larger: ``[m, 3]`` colours with strictly more pixels than the candidate.

    Returns:
        True when some interior mix of two larger colours reproduces the candidate to
        within BLEND_MAX_RESIDUAL.
    """
    point = color.astype(np.float64)
    for i in range(larger.shape[0]):
        for j in range(i + 1, larger.shape[0]):
            a, b = larger[i].astype(np.float64), larger[j].astype(np.float64)
            seg = b - a
            length_sq = float(seg @ seg)
            if length_sq == 0.0:
                continue
            t = float((point - a) @ seg / length_sq)
            if not (BLEND_T_MARGIN <= t <= 1.0 - BLEND_T_MARGIN):
                continue
            if float(np.linalg.norm(point - (a + t * seg))) <= BLEND_MAX_RESIDUAL:
                return True
    return False


def _edge_density(rgb: np.ndarray) -> float:
    """Fraction of pixels whose right/down neighbour differs by more than EDGE_GRAD_THRESH.

    Args:
        rgb: ``[H, W, 3]`` uint8 frame.

    Returns:
        Edge density in [0, 1].
    """
    frame = rgb.astype(np.int16)
    edges = np.zeros(frame.shape[:2], dtype=bool)
    edges[:, :-1] |= np.abs(frame[:, 1:] - frame[:, :-1]).max(axis=2) > EDGE_GRAD_THRESH
    edges[:-1, :] |= np.abs(frame[1:, :] - frame[:-1, :]).max(axis=2) > EDGE_GRAD_THRESH
    return float(np.count_nonzero(edges) / edges.size)


def audit_frame(rgb: np.ndarray, clip: str = "") -> PerceptionAudit:
    """Audit one first frame: palette, per-colour object counts, and a validity verdict.

    ANTI-ALIASING. Edge blends are suppressed in three places, by construction rather than
    by a cleanup pass, so that quantisation can never mint a phantom colour:

      1. Palette membership is earned by AREA MASS (PALETTE_MIN_SHARE). A halo is O(perimeter)
         and an object is O(area), so a blend shade normally never becomes a candidate at all.
      2. Per-pixel assignment is a BOUNDED-RADIUS nearest-palette lookup (ASSIGN_MAX_DIST).
         A 50% blend sits ~128 levels from both endpoints, so it is left UNASSIGNED — it is
         counted as evidence against the flat-colour assumption (via ``flat_coverage``)
         rather than being forced into a colour. Only near-endpoint blends (within 24 levels)
         are absorbed, and those merge into the object they hug, changing its area slightly
         and its COUNT not at all.
      3. When a frame has enough anti-aliased edges that a blend shade does clear the area
         floor (many small soft-edged objects), two rejection rules remove it: AA-1 drops any
         colour with no eroded interior (a sub-pixel ring), AA-2 drops a colour that is
         colinear in RGB between two larger-area colours and is still band-like. See the
         constants for why each has the bar it has.

    Args:
        rgb: ``[H, W, 3]`` uint8 RGB frame.
        clip: Identifier carried into the record.

    Returns:
        A populated :class:`PerceptionAudit`. ``valid`` is False whenever the flat-colour
        assumption failed; the counts are then diagnostics only.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an [H, W, 3] RGB frame, got shape {rgb.shape}")
    frame = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width = frame.shape[:2]
    n_pixels = height * width
    audit = PerceptionAudit(
        clip=clip,
        width=width,
        height=height,
        edge_density=_edge_density(frame),
        min_area_px=max(MIN_AREA_PX, int(MIN_AREA_FRAC * n_pixels)),
    )

    flat = frame.reshape(-1, 3).astype(np.int64)
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    codes, inverse, code_counts = np.unique(packed, return_inverse=True, return_counts=True)
    code_rgb = np.stack([(codes >> 16) & 0xFF, (codes >> 8) & 0xFF, codes & 0xFF], axis=1)

    palette, audit.n_candidate_colors = _candidate_palette(code_rgb, code_counts, n_pixels)

    # Pass 1 assigns against bin centres; refit each entry to the pixel-weighted median of
    # its own pixels (recovering the EXACT source RGB on a flat render, not a bin centre),
    # then assign again against the refitted colours.
    assign = _assign_codes(code_rgb, palette)
    if palette.shape[0]:
        refit = []
        for k in range(palette.shape[0]):
            members = assign == k
            if not members.any():
                refit.append(palette[k])
                continue
            weights = code_counts[members]
            refit.append(
                np.array([_weighted_median(code_rgb[members, c], weights) for c in range(3)])
            )
        palette = np.array(refit, dtype=np.int64)
        assign = _assign_codes(code_rgb, palette)

    # Rules AA-1 / AA-2: drop anti-alias artefacts, then re-assign against what survived.
    areas = np.array(
        [int(code_counts[assign == k].sum()) for k in range(palette.shape[0])], dtype=np.int64
    )
    survival: dict[int, float] = {}
    keep_idx: list[int] = []
    for k in np.argsort(-areas, kind="stable"):
        mask = (assign[inverse] == k).reshape(height, width)
        mask_area = int(mask.sum())
        survival[int(k)] = float(_erode4(mask).sum() / mask_area) if mask_area else 0.0
        if survival[int(k)] < MIN_EROSION_SURVIVAL:
            continue  # AA-1: hairline / sub-pixel ring, never an object colour
        larger = palette[areas > areas[k]]
        if survival[int(k)] < BLEND_EROSION_SURVIVAL and _is_blend(palette[k], larger):
            continue  # AA-2: a wide soft edge between two real colours
        keep_idx.append(int(k))
    if len(keep_idx) != palette.shape[0]:
        palette = palette[sorted(keep_idx)] if keep_idx else np.zeros((0, 3), dtype=np.int64)
        assign = _assign_codes(code_rgb, palette)

    assign_map = assign[inverse].reshape(height, width)
    audit.flat_coverage = float(np.count_nonzero(assign_map >= 0) / n_pixels)

    areas = np.array(
        [int(np.count_nonzero(assign_map == k)) for k in range(palette.shape[0])], dtype=np.int64
    )
    order = np.argsort(-areas, kind="stable")
    for rank, k in enumerate(order):
        mask = assign_map == int(k)
        mask_area = int(areas[k])
        is_background = rank == 0
        n_objects = 0
        n_objects_4 = 0
        if not is_background and mask_area:
            _, _, stats = label_components(mask, CONNECTIVITY)
            n_objects = int(np.count_nonzero(stats[1:, 4] >= audit.min_area_px))
            # FATAL-1 BRACKET. Connected components CANNOT separate two same-coloured
            # objects that touch: two abutting red squares are one component, and on a
            # grid board (the modal VBVR layout) that is the common case, not the tail.
            # No validity gate can see it — palette size, coverage, edge density and
            # background share are all identical. So we report BOTH connectivities:
            # 8 merges corner-touching pieces, 4 splits a diagonally-drawn path into
            # beads, and the truth is bracketed between them. When they disagree the
            # count for this frame is AMBIGUOUS and must not be quoted as ground truth.
            _, _, stats4 = label_components(mask, 4)
            n_objects_4 = int(np.count_nonzero(stats4[1:, 4] >= audit.min_area_px))
        color = tuple(int(c) for c in palette[k])
        audit.palette.append(
            ColorStat(
                hex=_to_hex(color),
                rgb=color,  # type: ignore[arg-type]
                name=color_name(color),
                pixels=mask_area,
                share=mask_area / n_pixels,
                is_background=is_background,
                n_objects=n_objects,
                n_objects_c4=n_objects_4,
                erosion_survival=float(_erode4(mask).sum() / mask_area) if mask_area else 0.0,
            )
        )

    for entry in audit.palette:
        if entry.is_background:
            audit.background_hex, audit.background_name = entry.hex, entry.name
            audit.background_share = entry.share
            continue
        audit.counts_by_color[entry.hex] = entry.n_objects
        audit.counts_by_name[entry.name] = audit.counts_by_name.get(entry.name, 0) + entry.n_objects
        audit.counts_by_name_c4[entry.name] = (
            audit.counts_by_name_c4.get(entry.name, 0) + entry.n_objects_c4
        )
    audit.total_objects = sum(audit.counts_by_name.values())
    audit.total_objects_c4 = sum(audit.counts_by_name_c4.values())
    audit.counts_ambiguous = audit.counts_by_name != audit.counts_by_name_c4

    _apply_validity_gates(audit, palette)
    return audit


def _apply_validity_gates(audit: PerceptionAudit, palette: np.ndarray) -> None:
    """Decide whether the flat-colour assumption held, and by what margin.

    Mutates ``audit`` in place, setting ``reasons``, ``valid`` and ``confidence``.

    Args:
        audit: The audit built so far.
        palette: ``[k, 3]`` final palette colours.
    """
    n_palette = palette.shape[0]
    chained = 0
    if n_palette >= CHAIN_GATE_MIN_PALETTE:
        for k in range(n_palette):
            others = np.delete(palette, k, axis=0)
            gaps = np.abs(others - palette[k]).max(axis=1)
            chained += int(gaps.min() <= PALETTE_CHAIN_DIST)
    chained_frac = chained / n_palette if n_palette else 0.0

    if n_palette == 0:
        audit.reasons.append("empty_palette")
    if n_palette > MAX_PALETTE_COLORS:
        audit.reasons.append("palette_too_large")
    if audit.flat_coverage < MIN_FLAT_COVERAGE:
        audit.reasons.append("low_flat_coverage")
    if audit.edge_density > MAX_EDGE_DENSITY:
        audit.reasons.append("high_edge_density")
    if audit.background_share < MIN_BACKGROUND_SHARE:
        audit.reasons.append("no_dominant_background")
    if audit.total_objects > MAX_TOTAL_OBJECTS:
        audit.reasons.append("shattered_components")
    if n_palette >= CHAIN_GATE_MIN_PALETTE and chained_frac > MAX_CHAINED_PALETTE_FRAC:
        audit.reasons.append("palette_is_a_continuum")
    # FATAL-2. A frame with no foreground colour cannot be evidence about objects, but it
    # passed every gate above (they all only ever complain about having TOO MUCH). A blank
    # or failed decode is exactly this shape: one palette entry, zero objects.
    if n_palette <= 1:
        audit.reasons.append("no_foreground")
    # FATAL-2 (cont.). A smooth 2-D gradient never exceeds EDGE_GRAD_THRESH per pixel, so
    # it scores edge_density ≈ 0 — indistinguishable from "clean render" to a one-sided
    # gate, and it used to score the HIGHEST confidence in the whole battery. A genuine
    # flat render containing objects necessarily has hard edges around them.
    if audit.edge_density < MIN_EDGE_DENSITY:
        audit.reasons.append("no_edges")
    # FATAL-3. The tell for a shaded/photographic frame that survives everything else: many
    # quantised bins clear the area floor, but merging + anti-alias rejection collapses them
    # to a handful. The dataclass already documented this ratio as "worth inspecting" and
    # then never gated on it — which is how a sky-gradient-plus-sun frame came back
    # valid=True with two asserted objects.
    if n_palette and audit.n_candidate_colors > MAX_CANDIDATE_PALETTE_RATIO * n_palette:
        audit.reasons.append("shaded_candidate_excess")

    audit.valid = not audit.reasons
    if not audit.valid:
        audit.confidence = 0.0
        return
    # Monotone worst-gate margin, NOT a probability: how far the frame sits from the
    # nearest refusal boundary, on each gate's own scale, minimised.
    #
    # FATAL-2 FIX — every margin here used to be ONE-SIDED and maximised by emptiness
    # ("fewer colours", "fewer edges"), so a blank frame and a pure gradient scored 0.958
    # while a real 3-object render scored 0.833. Any `confidence > τ` filter therefore
    # selected AGAINST the frames the tool works on. The palette and edge terms are now
    # two-sided: distance to the NEARER of their lower and upper bounds, so a frame is
    # confident only when it sits in the middle of the usable band.
    # The LOWER-side margins saturate over a small COMFORT band rather than over the whole
    # legal range. Normalising them by (MAX - MIN) would be wrong in a way that matters: a
    # perfectly healthy 3-colour render sits just above both floors, so it would score
    # (3-2)/22 ≈ 0.05 and be indistinguishable from a nearly-refused frame. What the lower
    # bound encodes is "not empty", and two palette entries above the floor — or one clean
    # object's worth of perimeter — already settles that.
    palette_margin = min(
        (n_palette - MIN_PALETTE_COLORS + 1) / PALETTE_COMFORT_ENTRIES,
        1.0 - n_palette / MAX_PALETTE_COLORS,
    )
    edge_margin = min(
        (audit.edge_density - MIN_EDGE_DENSITY)
        / max(1e-9, COMFORT_EDGE_DENSITY - MIN_EDGE_DENSITY),
        1.0 - audit.edge_density / MAX_EDGE_DENSITY,
    )
    candidate_ratio = audit.n_candidate_colors / n_palette if n_palette else 0.0
    margins = [
        (audit.flat_coverage - MIN_FLAT_COVERAGE) / max(1e-9, 1.0 - MIN_FLAT_COVERAGE),
        palette_margin,
        edge_margin,
        min(1.0, audit.background_share / MIN_BACKGROUND_SHARE),
        1.0 - chained_frac / MAX_CHAINED_PALETTE_FRAC,
        1.0 - candidate_ratio / MAX_CANDIDATE_PALETTE_RATIO,
    ]
    audit.confidence = float(np.clip(min(margins), 0.0, 1.0))
    # A frame whose two connectivities disagree still has a usable PALETTE, but its COUNTS
    # are bracketed, not determined. Surface that in the score rather than in prose only.
    if audit.counts_ambiguous:
        audit.confidence = min(audit.confidence, AMBIGUOUS_COUNT_CONFIDENCE)


# --------------------------------------------------------------------------- #
# Agreement with the VLM's asserted counts
# --------------------------------------------------------------------------- #
def clip_agreement(
    audit: PerceptionAudit,
    asserted_counts: Mapping[str, int],
    asserted_total: int | None = None,
) -> ClipAgreement:
    """Score one clip's VLM-asserted counts against the auditor's counts.

    Deliberately decoupled from B1's perception-text extractor: the asserted side is a plain
    ``{colour term: count}`` mapping, so this works whether the counts came from a parser,
    a hand annotation, or a future extractor that does not exist yet. Colour terms are folded
    through :func:`normalise_color_term` on both sides so that vocabulary differences
    ("gray"/"grey", "cyan"/"blue") do not masquerade as perception errors.

    Args:
        audit: The auditor's read of the frame.
        asserted_counts: Object count per colour term as asserted by the VLM.
        asserted_total: The VLM's total, when it stated one independently; defaults to the
            sum of ``asserted_counts``.

    Returns:
        A populated :class:`ClipAgreement`.
    """
    asserted: dict[str, int] = {}
    for term, count in asserted_counts.items():
        key = normalise_color_term(term)
        asserted[key] = asserted.get(key, 0) + int(count)
    audited = {normalise_color_term(k): v for k, v in audit.counts_by_name.items()}

    total_asserted = sum(asserted.values()) if asserted_total is None else int(asserted_total)
    union = set(audited) | set(asserted)
    shared = set(audited) & set(asserted)
    mae = (
        float(sum(abs(audited.get(t, 0) - asserted.get(t, 0)) for t in union) / len(union))
        if union
        else 0.0
    )
    return ClipAgreement(
        clip=audit.clip,
        audited_total=audit.total_objects,
        asserted_total=total_asserted,
        total_exact_match=audit.total_objects == total_asserted,
        total_abs_error=abs(audit.total_objects - total_asserted),
        per_color_mae=mae,
        # Two agreeing empty palettes are agreement, not 0/0.
        palette_jaccard=float(len(shared) / len(union)) if union else 1.0,
        n_shared_colors=len(shared),
        audit_only_colors=sorted(set(audited) - set(asserted)),
        asserted_only_colors=sorted(set(asserted) - set(audited)),
        audit_valid=audit.valid,
    )


def aggregate_agreement(clips: Sequence[ClipAgreement]) -> AgreementReport:
    """Aggregate per-clip agreement over VALID clips only.

    Args:
        clips: Per-clip agreement records.

    Returns:
        A populated :class:`AgreementReport`; every mean is 0.0 when no clip is valid (with
        ``n_valid`` saying so, so an empty denominator can never read as perfect agreement).
    """
    valid = [c for c in clips if c.audit_valid]
    if not valid:
        return AgreementReport(len(clips), 0, 0.0, 0.0, 0.0, 0.0)
    n = len(valid)
    return AgreementReport(
        n_clips=len(clips),
        n_valid=n,
        total_exact_match_rate=sum(c.total_exact_match for c in valid) / n,
        mean_total_abs_error=sum(c.total_abs_error for c in valid) / n,
        mean_per_color_mae=sum(c.per_color_mae for c in valid) / n,
        mean_palette_jaccard=sum(c.palette_jaccard for c in valid) / n,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames-dir", type=Path, help="tree of shipped first-frame PNGs")
    src.add_argument("--metadata-csv", type=Path, help="video,prompt CSV (real parser used)")
    p.add_argument("--base-path", type=Path, help="root the CSV's video paths are relative to")
    p.add_argument("--frame-glob", default="**/first_frame.png", help="glob under --frames-dir")
    p.add_argument("--out", type=Path, required=True, help="output JSONL, one record per clip")
    p.add_argument("--limit", type=int, default=0, help="cap clips (0 = all)")
    p.add_argument("--workers", type=int, default=4, help="threads decoding + auditing frames")
    p.add_argument(
        "--asserted-jsonl",
        type=Path,
        default=None,
        help="optional JSONL of VLM assertions ({clip, counts_by_name}); writes "
        "<out>.agreement.json alongside the audit",
    )
    return p.parse_args()


def load_csv_clips(csv_path: Path, limit: int) -> list[tuple[str, str]]:
    """Read a ``video,prompt`` CSV and return ``(clip_id, video_rel)`` pairs.

    Uses a real CSV reader: ~5% of VBVR prompts contain embedded newlines, so the file has
    multi-line quoted fields and line-based tools corrupt it.

    Args:
        csv_path: Path to the ``video,prompt`` CSV.
        limit: Cap the number of rows (0 = all).

    Returns:
        ``(clip_id, video_rel)`` pairs, where ``clip_id`` drops the trailing
        ``/ground_truth.mp4`` so it matches the key used by the eval harness's prompt map.
    """
    csv.field_size_limit(10**9)
    pairs: list[tuple[str, str]] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            video = (row.get(CSV_VIDEO) or "").strip()
            if not video:
                continue
            clip = video[: -len(GT_SUFFIX)] if video.endswith(GT_SUFFIX) else video
            pairs.append((clip, video))
            if limit and len(pairs) >= limit:
                break
    return pairs


def load_dir_clips(frames_dir: Path, pattern: str, limit: int) -> list[tuple[str, str]]:
    """Find first-frame PNGs under a directory and return ``(clip_id, abs_path)`` pairs.

    Args:
        frames_dir: Root to search.
        pattern: Glob relative to ``frames_dir``.
        limit: Cap the number of clips (0 = all).

    Returns:
        Sorted ``(clip_id, absolute path)`` pairs; ``clip_id`` is the PNG's parent directory
        relative to ``frames_dir`` (``<split>/<task>/<idx>`` on a bench-shaped tree).
    """
    pairs: list[tuple[str, str]] = []
    for path in sorted(frames_dir.glob(pattern)):
        pairs.append((path.parent.relative_to(frames_dir).as_posix(), str(path)))
        if limit and len(pairs) >= limit:
            break
    return pairs


def decode_first_frame(source: str, base_path: Path | None) -> np.ndarray:
    """Decode a clip's first frame as an ``[H, W, 3]`` uint8 RGB array.

    A PNG path is read with PIL; a CSV-relative video path goes through the repo's canonical
    decoder ``generate_plan_text.load_first_frame`` (imageio + ffmpeg), so this audit sees
    byte-identical pixels to what the VLM extractor was fed. That decoder is imported lazily
    and by path, exactly as ``scripts/analysis/plan_probe/encode_targets.py`` does, because
    its module imports the vLLM-backed extractor at module level and must never be pulled in
    on a CPU-only box (or at test time).

    Args:
        source: Absolute PNG path, or a video path relative to ``base_path``.
        base_path: Root for the video path; None for the PNG case.

    Returns:
        ``[H, W, 3]`` uint8 RGB.
    """
    from PIL import Image  # noqa: PLC0415

    if base_path is None:
        return np.asarray(Image.open(source).convert("RGB"), dtype=np.uint8)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from generate_plan_text import load_first_frame  # noqa: PLC0415

    return np.asarray(load_first_frame(base_path, source, 0), dtype=np.uint8)


def load_asserted(path: Path) -> dict[str, dict[str, int]]:
    """Load VLM-asserted per-colour counts keyed by clip.

    Args:
        path: JSONL with a ``clip`` field and a ``counts_by_name`` (or ``counts``) mapping.

    Returns:
        ``{clip: {colour term: count}}``.
    """
    asserted: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            counts = rec.get("counts_by_name") or rec.get("counts") or {}
            asserted[str(rec["clip"])] = {str(k): int(v) for k, v in counts.items()}
    return asserted


def main() -> None:
    """Audit every clip and write one JSONL record per frame."""
    args = parse_args()
    if args.metadata_csv is not None and args.base_path is None:
        raise SystemExit("--metadata-csv requires --base-path")

    if args.frames_dir is not None:
        clips, base = load_dir_clips(args.frames_dir, args.frame_glob, args.limit), None
    else:
        clips, base = load_csv_clips(args.metadata_csv, args.limit), args.base_path
    if not clips:
        raise SystemExit("no clips found — check --frames-dir/--frame-glob or --metadata-csv")
    logger.info("auditing %d clips with %d workers", len(clips), args.workers)

    def run_one(item: tuple[str, str]) -> PerceptionAudit | None:
        clip, source = item
        try:
            return audit_frame(decode_first_frame(source, base), clip)
        except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the pass
            logger.warning("skip %s: %s", clip, exc)
            return None

    # Threads, not processes: ffmpeg decode and the cv2 path both release the GIL, and the
    # frames never have to be pickled. Without cv2 the pure-numpy labeler holds the GIL for
    # its run loop, so --workers buys much less; that is a speed cost, never a correctness one.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    audits: list[PerceptionAudit] = []
    with args.out.open("w", encoding="utf-8") as fout, ThreadPoolExecutor(args.workers) as pool:
        for audit in pool.map(run_one, clips):
            if audit is None:
                continue
            audits.append(audit)
            fout.write(json.dumps(audit.to_dict()) + "\n")

    n_valid = sum(a.valid for a in audits)
    logger.info(
        "wrote %d/%d audits to %s — %d valid (%.1f%%), mean objects %.2f on valid clips",
        len(audits),
        len(clips),
        args.out,
        n_valid,
        100.0 * n_valid / max(1, len(audits)),
        sum(a.total_objects for a in audits if a.valid) / max(1, n_valid),
    )
    for reason in (
        "empty_palette",
        "low_flat_coverage",
        "high_edge_density",
        "palette_too_large",
        "palette_is_a_continuum",
        "no_dominant_background",
        "shattered_components",
    ):
        n = sum(reason in a.reasons for a in audits)
        if n:
            logger.info("  refused %4d clips: %s", n, reason)

    if args.asserted_jsonl is not None:
        asserted = load_asserted(args.asserted_jsonl)
        scored = [clip_agreement(a, asserted[a.clip]) for a in audits if a.clip in asserted]
        report = aggregate_agreement(scored)
        out = args.out.with_suffix(args.out.suffix + ".agreement.json")
        out.write_text(
            json.dumps(
                {"summary": report.to_dict(), "clips": [c.to_dict() for c in scored]}, indent=2
            )
        )
        logger.info("agreement over %d joined clips -> %s: %s", len(scored), out, report.to_dict())


if __name__ == "__main__":
    main()
