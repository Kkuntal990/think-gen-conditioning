"""Tests for the classical-CV perception auditor (CPU-only, no image/video files).

Fixtures are synthesised with numpy so the whole suite stays laptop-runnable: nothing here
opens a PNG, decodes an mp4, imports cv2/imageio/torch, or touches the network. The frames
are built with KNOWN object counts, which is the only way to test a "ground truth" tool —
the point of the auditor is that the answer is checkable, so the tests check it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "perception_audit", Path(__file__).parent.parent / "scripts/analysis/perception_audit.py"
)
pa = importlib.util.module_from_spec(_SPEC)
# Register before exec: @dataclass resolves string annotations (PEP 563) by looking the
# defining module up in sys.modules, and crashes on None if it was never registered.
sys.modules[_SPEC.name] = pa
_SPEC.loader.exec_module(pa)

WHITE = (255, 255, 255)
RED = (214, 39, 40)
BLUE = (31, 119, 180)
GREEN = (44, 160, 44)


# --------------------------------------------------------------------------- #
# fixture builders
# --------------------------------------------------------------------------- #
def _canvas(height: int, width: int, color: tuple[int, int, int]) -> np.ndarray:
    """Flat RGB canvas of the given colour."""
    return np.tile(np.array(color, dtype=np.uint8), (height, width, 1))


def _rect(
    img: np.ndarray, top: int, left: int, height: int, width: int, color: tuple[int, int, int]
) -> None:
    """Paint a hard-edged filled rectangle in place."""
    img[top : top + height, left : left + width] = np.array(color, dtype=np.uint8)


def _disc(
    img: np.ndarray,
    cy: int,
    cx: int,
    radius: float,
    color: tuple[int, int, int],
    soft: float = 1.0,
) -> None:
    """Paint an alpha-blended disc in place — the anti-aliasing the auditor must survive.

    ``soft`` is the width in pixels of the coverage ramp: 1.0 is ordinary rasteriser
    anti-aliasing, larger values imitate a heavier blur (or an mp4's ringing), which is what
    generates enough blend mass to threaten the palette.
    """
    ys, xs = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    dist = np.sqrt((ys - cy) ** 2.0 + (xs - cx) ** 2.0)
    alpha = np.clip((radius + soft / 2.0 - dist) / soft, 0.0, 1.0)[..., None]
    img[:] = np.round(img.astype(np.float64) * (1.0 - alpha) + np.array(color) * alpha).astype(
        np.uint8
    )


# --------------------------------------------------------------------------- #
# counting on flat frames
# --------------------------------------------------------------------------- #
def test_flat_rectangles_recover_exact_counts_and_palette() -> None:
    img = _canvas(256, 256, WHITE)
    for i in range(3):
        _rect(img, 20, 20 + i * 60, 40, 40, RED)
    for i in range(2):
        _rect(img, 140, 30 + i * 90, 50, 50, BLUE)

    audit = pa.audit_frame(img, clip="In-Domain_50/G-1/00000")

    assert audit.valid, audit.reasons
    assert audit.total_objects == 5
    assert audit.counts_by_name == {"red": 3, "blue": 2}
    assert {c.hex for c in audit.palette} == {pa._to_hex(WHITE), pa._to_hex(RED), pa._to_hex(BLUE)}
    assert audit.confidence > 0.0


def test_background_is_the_dominant_large_area_colour() -> None:
    img = _canvas(200, 200, WHITE)
    _rect(img, 10, 10, 60, 60, RED)
    audit = pa.audit_frame(img)

    assert audit.background_hex == pa._to_hex(WHITE)
    assert audit.background_name == "white"
    assert audit.background_share == pytest.approx(1.0 - 3600 / 40000)
    # The background is subtracted, never counted as an object.
    assert pa._to_hex(WHITE) not in audit.counts_by_color
    assert audit.total_objects == 1


def test_palette_colours_are_the_exact_source_rgb_not_a_bin_centre() -> None:
    """Refitting to the per-channel median must recover the generator's literal RGB."""
    img = _canvas(128, 128, WHITE)
    _rect(img, 20, 20, 60, 60, RED)
    audit = pa.audit_frame(img)
    assert {c.rgb for c in audit.palette} == {WHITE, RED}


def test_same_colour_objects_far_apart_are_separate_components() -> None:
    img = _canvas(128, 256, WHITE)
    for i in range(4):
        _rect(img, 40, 10 + i * 60, 40, 40, GREEN)
    audit = pa.audit_frame(img)
    assert audit.counts_by_name == {"green": 4}


# --------------------------------------------------------------------------- #
# anti-aliasing
# --------------------------------------------------------------------------- #
def test_antialiased_discs_do_not_inflate_counts_or_mint_phantom_colours() -> None:
    """Ordinary 1-px rasteriser anti-aliasing: blend mass is below the palette area floor."""
    img = _canvas(256, 256, WHITE)
    for i in range(2):
        for j in range(2):
            _disc(img, 60 + i * 120, 60 + j * 120, 24.0, RED)

    audit = pa.audit_frame(img)

    assert audit.valid, audit.reasons
    assert audit.total_objects == 4
    assert audit.counts_by_name == {"red": 4}
    assert len(audit.palette) == 2  # white + red, no pink/salmon halo colour
    assert audit.flat_coverage > 0.95


def test_heavy_antialiasing_blend_shades_are_rejected_not_promoted_to_objects() -> None:
    """Enough soft edges that blend shades DO clear the area floor — AA-1/AA-2 must fire."""
    img = _canvas(256, 256, WHITE)
    n = 0
    for i in range(5):
        for j in range(5):
            _disc(img, 26 + i * 51, 26 + j * 51, 11.0, RED, soft=4.0)
            n += 1

    audit = pa.audit_frame(img)

    assert n == 25
    assert audit.total_objects == 25
    assert audit.counts_by_name == {"red": 25}
    assert {c.name for c in audit.palette} == {"white", "red"}
    # The blend shades were numerous enough to be candidates, and were then thrown out.
    assert audit.n_candidate_colors > len(audit.palette)


def test_a_genuine_colour_between_two_others_is_not_mistaken_for_a_blend() -> None:
    """AA-2 rejects blends; a solid purple square between red and blue must survive it."""
    img = _canvas(256, 256, WHITE)
    _rect(img, 20, 20, 70, 70, (255, 0, 0))
    _rect(img, 20, 150, 70, 70, (0, 0, 255))
    _rect(img, 150, 90, 60, 60, (128, 0, 128))  # exactly the midpoint in RGB

    audit = pa.audit_frame(img)

    assert audit.valid, audit.reasons
    assert audit.counts_by_name == {"red": 1, "blue": 1, "purple": 1}


# --------------------------------------------------------------------------- #
# speck filtering
# --------------------------------------------------------------------------- #
def test_specks_below_min_area_are_ignored() -> None:
    img = _canvas(256, 256, WHITE)
    _rect(img, 40, 40, 60, 60, RED)
    for i in range(12):  # 2x2 crumbs = 4 px, far below MIN_AREA_PX
        _rect(img, 200, 10 + i * 18, 2, 2, RED)

    audit = pa.audit_frame(img)

    assert audit.counts_by_name == {"red": 1}
    assert audit.min_area_px == pa.MIN_AREA_PX


def test_min_area_threshold_scales_with_frame_resolution() -> None:
    small = pa.audit_frame(_canvas(240, 320, WHITE))
    large = pa.audit_frame(_canvas(1024, 1024, WHITE))
    assert small.min_area_px == pa.MIN_AREA_PX
    assert large.min_area_px == int(pa.MIN_AREA_FRAC * 1024 * 1024)
    assert large.min_area_px > small.min_area_px


# --------------------------------------------------------------------------- #
# the refusal path — a photographic frame must NEVER yield a confident count
# --------------------------------------------------------------------------- #
def test_uniform_noise_frame_is_invalid() -> None:
    rng = np.random.default_rng(20260813)
    audit = pa.audit_frame(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8))

    assert not audit.valid
    assert audit.confidence == 0.0
    assert "empty_palette" in audit.reasons
    assert "high_edge_density" in audit.reasons


def test_smooth_gradient_frame_is_invalid() -> None:
    """Uniform quantisation slices a ramp into plausible-looking flat bands; the continuum
    gate is what catches it, since every band is wide enough to survive erosion."""
    ramp = np.linspace(0, 255, 512, dtype=np.float64)
    img = np.repeat(np.tile(ramp, (256, 1))[..., None], 3, axis=2).astype(np.uint8)

    audit = pa.audit_frame(img)

    assert not audit.valid
    assert audit.confidence == 0.0
    assert "palette_is_a_continuum" in audit.reasons or "no_dominant_background" in audit.reasons


def test_photographic_like_frame_never_yields_a_confident_object_count() -> None:
    """Smooth 2-D shading plus fine texture — the case the flat-colour assumption breaks on."""
    rng = np.random.default_rng(7)
    ys, xs = np.mgrid[0:256, 0:256]
    base = np.stack(
        [120 + 0.45 * xs, 90 + 0.42 * ys, 200 - 0.35 * (xs + ys) / 2.0], axis=2
    ) + rng.normal(0.0, 14.0, size=(256, 256, 3))
    audit = pa.audit_frame(np.clip(base, 0, 255).astype(np.uint8))

    assert not audit.valid
    assert audit.confidence == 0.0
    assert audit.reasons  # and it says why, in machine-readable slugs


def test_a_valid_flat_frame_and_an_invalid_one_are_distinguished_by_the_flag() -> None:
    flat = _canvas(256, 256, WHITE)
    _rect(flat, 40, 40, 60, 60, RED)
    rng = np.random.default_rng(1)
    noisy = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)

    assert pa.audit_frame(flat).valid
    assert not pa.audit_frame(noisy).valid


# --------------------------------------------------------------------------- #
# connected-component labeler
# --------------------------------------------------------------------------- #
def test_diagonal_touch_is_one_object_under_8_connectivity_and_two_under_4() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:6, 2:6] = True
    mask[6:10, 6:10] = True  # shares exactly one corner with the first block

    assert pa._label_components_numpy(mask, 8)[0] - 1 == 1
    assert pa._label_components_numpy(mask, 4)[0] - 1 == 2


def test_labeler_stats_report_area_and_bounding_box() -> None:
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:10, 6:14] = True
    n_labels, labels, stats = pa.label_components(mask, 8)

    assert n_labels == 2
    assert stats[1].tolist() == [6, 4, 8, 6, 48]
    assert int(labels.max()) == 1


def test_labeler_handles_an_empty_mask() -> None:
    n_labels, labels, stats = pa.label_components(np.zeros((8, 8), dtype=bool), 8)
    assert n_labels == 1
    assert not labels.any()
    assert stats[0, 4] == 64


def test_u_shape_is_a_single_component() -> None:
    """A concave shape is where a naive row-run merge goes wrong if unions are dropped."""
    mask = np.zeros((20, 20), dtype=bool)
    mask[4:16, 4:7] = True
    mask[4:16, 13:16] = True
    mask[13:16, 4:16] = True
    assert pa._label_components_numpy(mask, 4)[0] - 1 == 1


@pytest.mark.skipif(
    importlib.util.find_spec("cv2") is None, reason="cv2 is optional and absent from the dev venv"
)
def test_numpy_labeler_matches_cv2_on_a_random_mask() -> None:
    import cv2

    rng = np.random.default_rng(20260813)
    mask = rng.random((64, 64)) < 0.35
    for connectivity in (4, 8):
        n_ours, ours = pa._label_components_numpy(mask, connectivity)
        n_cv2, theirs = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=connectivity
        )[:2]
        assert n_ours == n_cv2
        ours_areas = sorted(np.bincount(ours.ravel())[1:].tolist())
        cv2_areas = sorted(np.bincount(theirs.ravel())[1:].tolist())
        assert ours_areas == cv2_areas


# --------------------------------------------------------------------------- #
# colour naming
# --------------------------------------------------------------------------- #
def test_colour_naming_maps_palette_rgb_to_basic_terms() -> None:
    assert pa.color_name((214, 39, 40)) == "red"
    assert pa.color_name((31, 119, 180)) == "blue"
    assert pa.color_name((44, 160, 44)) == "green"
    assert pa.color_name((255, 255, 255)) == "white"
    assert pa.color_name((0, 0, 0)) == "black"


def test_colour_term_normalisation_folds_vlm_vocabulary() -> None:
    assert pa.normalise_color_term("Gray") == "grey"
    assert pa.normalise_color_term("  CYAN ") == "blue"
    assert pa.normalise_color_term("dark blue") == "blue"
    assert pa.normalise_color_term("magenta") == "purple"
    # Unrecognised terms survive as themselves so they surface as disagreement.
    assert pa.normalise_color_term("chartreuse") == "chartreuse"


# --------------------------------------------------------------------------- #
# agreement with the VLM's asserted counts
# --------------------------------------------------------------------------- #
def _audit(counts: dict[str, int], valid: bool = True, clip: str = "c") -> "pa.PerceptionAudit":
    """Hand-built audit carrying only the fields the agreement function reads."""
    return pa.PerceptionAudit(
        clip=clip,
        width=1,
        height=1,
        counts_by_name=dict(counts),
        total_objects=sum(counts.values()),
        valid=valid,
    )


def test_agreement_is_perfect_when_the_vlm_matches_the_auditor() -> None:
    agree = pa.clip_agreement(_audit({"red": 3, "blue": 2}), {"red": 3, "blue": 2})

    assert agree.total_exact_match
    assert agree.total_abs_error == 0
    assert agree.per_color_mae == 0.0
    assert agree.palette_jaccard == 1.0
    assert agree.audit_only_colors == [] and agree.asserted_only_colors == []


def test_agreement_scores_a_miscount_and_a_hallucinated_colour() -> None:
    agree = pa.clip_agreement(_audit({"red": 3, "blue": 2}), {"red": 5, "green": 1})

    assert not agree.total_exact_match
    assert agree.audited_total == 5 and agree.asserted_total == 6
    assert agree.total_abs_error == 1
    # union = {red, blue, green}; errors 2, 2, 1
    assert agree.per_color_mae == pytest.approx(5 / 3)
    assert agree.palette_jaccard == pytest.approx(1 / 3)
    assert agree.audit_only_colors == ["blue"]
    assert agree.asserted_only_colors == ["green"]


def test_agreement_normalises_colour_vocabulary_on_both_sides() -> None:
    agree = pa.clip_agreement(_audit({"grey": 2, "blue": 1}), {"Gray": 2, "cyan": 1})
    assert agree.palette_jaccard == 1.0
    assert agree.per_color_mae == 0.0
    assert agree.total_exact_match


def test_agreement_accepts_an_independently_stated_total() -> None:
    agree = pa.clip_agreement(_audit({"red": 2}), {"red": 2}, asserted_total=7)
    assert agree.asserted_total == 7
    assert not agree.total_exact_match
    assert agree.total_abs_error == 5


def test_two_empty_palettes_agree_rather_than_dividing_by_zero() -> None:
    agree = pa.clip_agreement(_audit({}), {})
    assert agree.palette_jaccard == 1.0
    assert agree.per_color_mae == 0.0
    assert agree.total_exact_match


def test_aggregate_agreement_uses_valid_clips_only() -> None:
    scored = [
        pa.clip_agreement(_audit({"red": 3}, clip="a"), {"red": 3}),
        pa.clip_agreement(_audit({"red": 3}, clip="b"), {"red": 4}),
        # An invalid audit is not ground truth: it must not enter any mean.
        pa.clip_agreement(_audit({"red": 99}, valid=False, clip="c"), {"red": 1}),
    ]
    report = pa.aggregate_agreement(scored)

    assert report.n_clips == 3
    assert report.n_valid == 2
    assert report.total_exact_match_rate == pytest.approx(0.5)
    assert report.mean_total_abs_error == pytest.approx(0.5)
    assert report.mean_palette_jaccard == pytest.approx(1.0)


def test_aggregate_agreement_with_no_valid_clip_reports_zero_not_perfection() -> None:
    report = pa.aggregate_agreement(
        [pa.clip_agreement(_audit({"red": 1}, valid=False), {"red": 1})]
    )
    assert report.n_valid == 0
    assert report.total_exact_match_rate == 0.0
    assert report.mean_palette_jaccard == 0.0


# --------------------------------------------------------------------------- #
# serialisation
# --------------------------------------------------------------------------- #
def test_audit_to_dict_is_json_serialisable_with_nested_palette() -> None:
    img = _canvas(128, 128, WHITE)
    _rect(img, 20, 20, 40, 40, RED)
    payload = json.loads(json.dumps(pa.audit_frame(img, clip="x/y/0").to_dict()))

    assert payload["clip"] == "x/y/0"
    assert payload["valid"] is True
    assert payload["counts_by_name"] == {"red": 1}
    assert isinstance(payload["palette"], list)
    assert set(payload["palette"][0]) >= {"hex", "rgb", "name", "pixels", "n_objects"}


def test_agreement_dataclasses_are_json_serialisable() -> None:
    agree = pa.clip_agreement(_audit({"red": 1}), {"red": 2})
    report = pa.aggregate_agreement([agree])
    assert json.loads(json.dumps(agree.to_dict()))["total_abs_error"] == 1
    assert json.loads(json.dumps(report.to_dict()))["n_valid"] == 1


# --------------------------------------------------------------------------- #
# Adversarial-review regressions (FATAL-1 .. FATAL-3)
#
# These encode the cases the first version got WRONG WHILE REPORTING valid=True, which is
# the only failure mode that actually matters here: a refusal costs a datapoint, but a
# confident wrong count corrupts the measurement the auditor exists to provide.
# --------------------------------------------------------------------------- #
def test_blank_frame_is_refused_not_maximally_confident() -> None:
    """FATAL-2: every gate used to be one-sided, so emptiness scored HIGHEST (0.958).

    A failed or blank decode was the most confident audit the tool could emit, which
    inverts any `confidence > tau` filter: it selects against the frames that work.
    """
    audit = pa.audit_frame(_canvas(240, 320, WHITE), "blank")
    assert not audit.valid
    assert audit.confidence == 0.0
    assert "no_foreground" in audit.reasons


def test_smooth_gradient_has_no_edges_and_is_refused() -> None:
    """FATAL-2: a smooth ramp never clears EDGE_GRAD_THRESH per pixel, so edge_density is
    ~0 — which a one-sided "below MAX" test reads as a pristine render."""
    frame = _canvas(240, 320, WHITE)
    ramp = np.linspace(0, 255, frame.shape[1], dtype=np.uint8)[None, :]
    for ch in range(3):
        frame[:, :, ch] = ramp
    audit = pa.audit_frame(frame, "gradient")
    assert not audit.valid
    assert "no_edges" in audit.reasons


def test_shaded_frame_is_caught_by_the_candidate_to_palette_ratio() -> None:
    """FATAL-3: a sky gradient plus a soft sun passed EVERY gate and asserted 2 objects.

    The tell was computed and then ignored: many quantised bins clear the area floor but
    collapse to a handful of palette entries (measured 15 -> 3).
    """
    frame = _canvas(240, 320, WHITE)
    half = frame.shape[0] // 2
    width = frame.shape[1]
    frame[:half] = np.stack([np.linspace(150, 220, half, dtype=np.uint8)] * width, 1)[
        :, :, None
    ].repeat(3, 2)
    frame[half:] = np.stack([np.linspace(120, 90, half, dtype=np.uint8)] * width, 1)[
        :, :, None
    ].repeat(3, 2)
    yy, xx = np.mgrid[0 : frame.shape[0], 0:width]
    sun = np.clip(1 - (np.sqrt((yy - 60) ** 2 + (xx - 80) ** 2) / 45), 0, 1)[:, :, None]
    frame[:] = (frame * (1 - sun) + np.array([250, 240, 190]) * sun).astype(np.uint8)
    audit = pa.audit_frame(frame, "sky")
    assert not audit.valid
    assert audit.total_objects == 0 or audit.confidence == 0.0


def test_real_flat_renders_outrank_every_refused_frame() -> None:
    """The ordering that FATAL-2 had backwards: genuine renders must be the confident ones."""
    frame = _canvas(240, 320, WHITE)
    _rect(frame, 20, 20, 40, 40, RED)
    _rect(frame, 20, 120, 40, 40, RED)
    _rect(frame, 140, 60, 40, 40, BLUE)
    audit = pa.audit_frame(frame, "flat3")
    assert audit.valid
    assert audit.total_objects == 3
    assert audit.confidence > pa.audit_frame(_canvas(240, 320, WHITE), "blank").confidence
    assert audit.confidence > 0.4


def test_corner_touching_same_colour_objects_are_flagged_ambiguous() -> None:
    """FATAL-1, the detectable half: 8-connectivity merges a shared corner, 4 does not.

    The truth is BRACKETED between the two counts; the point estimate is not ground truth.
    """
    frame = _canvas(240, 320, WHITE)
    _rect(frame, 20, 20, 40, 40, RED)
    _rect(frame, 60, 60, 40, 40, RED)
    audit = pa.audit_frame(frame, "corner")
    assert audit.counts_ambiguous
    assert (audit.total_objects, audit.total_objects_c4) == (1, 2)
    assert audit.confidence <= pa.AMBIGUOUS_COUNT_CONFIDENCE


@pytest.mark.xfail(
    reason=(
        "FATAL-1 RESIDUAL, unfixable by connectivity: two same-coloured objects sharing an "
        "EDGE merge under 4- AND 8-connectivity, so the bracket cannot see them and the "
        "audit reports 1 object with valid=True. This is why counts are demoted from ground "
        "truth to a bracketed diagnostic, and why per-family count truth must come from the "
        "clips shipping metadata.json plus a hand-count calibration.",
        # noqa: E501
    ),
    strict=True,
)
def test_edge_abutting_same_colour_objects_are_undercounted() -> None:
    frame = _canvas(240, 320, WHITE)
    _rect(frame, 20, 20, 40, 40, RED)
    _rect(frame, 20, 60, 40, 40, RED)
    audit = pa.audit_frame(frame, "abut")
    assert audit.total_objects == 2  # reports 1
