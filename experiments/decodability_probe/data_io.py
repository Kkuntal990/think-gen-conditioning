"""Data plumbing for the VLM-reasoning-cache decodability probe.

THROWAWAY research probe — self-contained, imports NOTHING from ``src/`` or
``scripts/``. Everything it needs from the main pipeline (cache schema, path
mapping, region/stage codes) is re-implemented locally below so this experiment
can never entangle the training/eval code.

What lives here:
  * clip discovery over the VBVR-Bench GT tree (``list_clips``)
  * the trivial GT-dir -> reasoning-cache-path mapping (``cache_path_for``)
  * STREAMING cache loading + reasoning pooling, global + capped-sequential
    (``load_reasoning`` / ``iter_reasoning``) — one ``.pt`` in RAM at a time
  * per-fold mean-centering helpers (``fit_mean`` / ``center``) so the probe
    module can fit the "massive-activation" mean on the TRAIN fold only

On-disk cache schema (from the frozen Qwen3-VL-8B planning extractor), loaded
with ``torch.load(..., weights_only=False)`` -> dict with keys:
    hidden       : bf16 tensor [L=8, T, d=4096]   (8 tap layers, T tokens, 4096-d)
    token_region : int   tensor [T]               (per-token region code, see below)
    stage_mask   : int8  tensor [T]               (bit0=prefill view, bit1=postgen view)
    (+ prompt / tap_layers / finish_reason / ... which we ignore here)

Region codes (re-declared locally to avoid importing conditioning.py):
    OTHER=0  IMAGE=1  INSTRUCTION=2  THINK=3
d_vlm and n_tap (=L) are read from the cache at runtime, never hard-coded.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
# Local re-declaration of pipeline constants (do NOT import from src/).
# --------------------------------------------------------------------------- #

# Per-token region codes, mirrored from conditioning.TokenRegion.
REGION_OTHER = 0
REGION_IMAGE = 1
REGION_INSTRUCTION = 2
REGION_THINK = 3
REGION_NAMES = {
    REGION_OTHER: "other",
    REGION_IMAGE: "image",
    REGION_INSTRUCTION: "instruction",
    REGION_THINK: "think",
}

# stage_mask is a bitmask (int8): bit0 (=1) -> prefill view, bit1 (=2) -> postgen view.
STAGE_BIT_PREFILL = 1
STAGE_BIT_POSTGEN = 2

# The two VBVR-Bench splits (In-Domain vs Out-of-Domain). We only ever walk these
# top-level dirs, so co-located dirs such as ``vlm_cache/`` are never traversed.
DEFAULT_SPLITS: tuple[str, ...] = ("In-Domain_50", "Out-of-Domain_50")

# Default cluster paths (all on the /outputs cephfs PVC).
DEFAULT_GT_BASE = "/outputs/vbvr-bench"
DEFAULT_CACHE_ROOT = "/outputs/vbvr-bench/vlm_cache/qwen3vl8b-planning"
DEFAULT_OUT_DIR = "/outputs/analysis/decodability_probe"

# Filenames inside each GT clip dir and each cache dir.
# NOTE: there is NO ``final_frame.png`` in the VBVR-Bench GT tree — the pipeline's
# own discovery (scripts/eval/run_vbvr_bench.py) only references first_frame.png,
# prompt.txt and ground_truth.mp4. The "final frame" target is therefore derived
# from the LAST decoded frame of ground_truth.mp4 (see encode_targets.py).
FN_FIRST_FRAME = "first_frame.png"
FN_VIDEO = "ground_truth.mp4"
FN_PROMPT = "prompt.txt"
FN_CACHE = "ground_truth.pt"


# --------------------------------------------------------------------------- #
# Clip record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Clip:
    """One VBVR-Bench instance and the paths to its GT + reasoning cache.

    ``clip_id`` is the canonical, ordering-stable id shared across every module
    of this experiment: ``"<split>/<task>/<idx>"``.
    """

    clip_id: str
    split: str  # e.g. "In-Domain_50" (the in/out-of-domain axis)
    task: str  # the task-family directory name
    idx: str  # the instance directory name (0..4 typically)
    gt_dir: Path  # <gt_base>/<split>/<task>/<idx>
    cache_path: Path  # <cache_root>/<split>/<task>/<idx>/ground_truth.pt

    # ---- convenience path accessors -------------------------------------- #
    @property
    def first_frame(self) -> Path:
        return self.gt_dir / FN_FIRST_FRAME

    # No ``final_frame`` path property: the final-frame target is derived from the
    # last decoded frame of ``video`` (ground_truth.mp4), not a nonexistent PNG.

    @property
    def video(self) -> Path:
        return self.gt_dir / FN_VIDEO

    @property
    def prompt_path(self) -> Path:
        return self.gt_dir / FN_PROMPT

    @property
    def family(self) -> str:
        """Group key for cross-family GroupKFold: ``"<split>/<task>"``.

        Scoped by split so an identically-named task in both domains is never
        treated as the same held-out group.
        """
        return f"{self.split}/{self.task}"

    def read_prompt(self) -> str:
        """Read prompt.txt (empty string if missing)."""
        try:
            return self.prompt_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""


# --------------------------------------------------------------------------- #
# Path mapping + discovery
# --------------------------------------------------------------------------- #
def cache_path_for(gt_base: str | Path, cache_root: str | Path, clip: Clip) -> Path:
    """The reasoning cache path for a clip: the trivial GT->cache mapping.

    The cache tree mirrors the GT tree ``<split>/<task>/<idx>`` and stores the
    per-clip cache as ``ground_truth.pt``. ``gt_base`` is accepted for symmetry
    with the requested signature but is not needed (the clip already carries its
    split/task/idx), so the mapping is purely ``cache_root/<split>/<task>/<idx>``.
    """
    _ = gt_base  # unused; kept for the documented signature
    return Path(cache_root) / clip.split / clip.task / clip.idx / FN_CACHE


def list_clips(
    gt_base: str | Path = DEFAULT_GT_BASE,
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    splits: Sequence[str] = DEFAULT_SPLITS,
    require_cache: bool = True,
    require_gt: bool = True,
) -> list[Clip]:
    """Discover VBVR-Bench clips under ``gt_base`` and match reasoning caches.

    Walks ONLY the named ``splits`` (so sibling dirs like ``vlm_cache/`` are
    never traversed), then ``<task>/<idx>`` beneath each. A clip is included when:
      * ``require_gt``    -> the GT files that actually exist in the tree
        (first_frame.png + prompt.txt + ground_truth.mp4) are present, and
      * ``require_cache`` -> its ``ground_truth.pt`` cache exists.

    Returns a list sorted by ``clip_id`` (deterministic, stable ordering used by
    every downstream module).
    """
    gt_base = Path(gt_base)
    clips: list[Clip] = []

    for split in splits:
        split_dir = gt_base / split
        if not split_dir.is_dir():
            warnings.warn(f"[data_io] split dir missing, skipping: {split_dir}")
            continue

        for task_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            task = task_dir.name
            for idx_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
                idx = idx_dir.name
                cache_path = Path(cache_root) / split / task / idx / FN_CACHE
                clip = Clip(
                    clip_id=f"{split}/{task}/{idx}",
                    split=split,
                    task=task,
                    idx=idx,
                    gt_dir=idx_dir,
                    cache_path=cache_path,
                )

                if require_gt and not _has_all_gt(clip):
                    continue
                if require_cache and not clip.cache_path.is_file():
                    continue
                clips.append(clip)

    clips.sort(key=lambda c: c.clip_id)
    return clips


def _has_all_gt(clip: Clip) -> bool:
    # Match the pipeline's own list_samples: first_frame.png + prompt.txt +
    # ground_truth.mp4. (There is no final_frame.png in the GT tree; the final
    # frame is taken from the mp4's last frame in encode_targets.)
    return clip.first_frame.is_file() and clip.video.is_file() and clip.prompt_path.is_file()


# --------------------------------------------------------------------------- #
# Cache loading + reasoning pooling (STREAMING: one .pt at a time)
# --------------------------------------------------------------------------- #
def _load_cache(cache_path: str | Path) -> dict:
    """Load one reasoning cache to CPU. Heavy import kept local by design."""
    import torch  # local import: keeps module import-light for laptop use

    rec = torch.load(str(cache_path), map_location="cpu", weights_only=False)
    if "hidden" not in rec:
        raise KeyError(f"cache missing 'hidden': {cache_path}")
    return rec


def _to_f32_np(t) -> np.ndarray:
    """torch tensor (possibly bf16) -> contiguous float32 numpy."""
    return t.detach().to(dtype=__import__("torch").float32).cpu().numpy()


def cache_meta(clip: Clip) -> dict:
    """Read shape/availability metadata for one cache without pooling.

    Returns ``{n_tap, n_tokens, d_vlm, has_stage, has_region, regions_present}``.
    Use this once at startup to infer ``d_vlm``/``n_tap`` (never hard-code them).
    """
    rec = _load_cache(clip.cache_path)
    hidden = rec["hidden"]
    L, T, d = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
    has_stage = "stage_mask" in rec and rec["stage_mask"] is not None
    has_region = "token_region" in rec and rec["token_region"] is not None
    has_num_answer = "num_answer_tokens" in rec and rec["num_answer_tokens"] is not None
    regions_present: list[int] = []
    if has_region:
        regions_present = sorted(int(x) for x in np.unique(_int_np(rec["token_region"])))
    return {
        "n_tap": L,
        "n_tokens": T,
        "d_vlm": d,
        "has_stage": bool(has_stage),
        "has_region": bool(has_region),
        "has_num_answer": bool(has_num_answer),
        "regions_present": regions_present,
    }


def infer_dims(clips: Sequence[Clip]) -> dict:
    """Infer (n_tap, d_vlm, has_stage) from the first readable cache."""
    for clip in clips:
        try:
            return cache_meta(clip)
        except Exception as exc:  # noqa: BLE001 - probe util, best-effort
            warnings.warn(f"[data_io] infer_dims skipping {clip.clip_id}: {exc}")
    raise RuntimeError("infer_dims: no readable cache among the provided clips")


def _int_np(t) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.int64).ravel()


def _token_mask(
    n_tokens: int,
    token_region: np.ndarray | None,
    stage_mask: np.ndarray | None,
    regions: Sequence[int] | None,
    stage: str,
) -> np.ndarray:
    """Boolean [T] keep-mask from optional region + stage filters (AND-combined).

    ``stage`` in {"all","prefill","postgen"}. Missing metadata -> that filter is
    a no-op (with a warning). If the combined filter empties the token set we
    RAISE (never silently fall back to all tokens): substituting a different token
    set would contaminate the reasoning feature the probe is trying to measure
    (e.g. THINK-only + prefill legitimately yields 0 tokens, since THINK is
    generated post-prefill). ``iter_reasoning`` catches this and skips the clip.
    """
    keep = np.ones(n_tokens, dtype=bool)

    if regions is not None:
        if token_region is None:
            warnings.warn("[data_io] region filter requested but token_region absent; ignoring")
        else:
            rset = set(int(r) for r in regions)
            keep &= np.isin(token_region, list(rset))

    if stage != "all":
        if stage_mask is None:
            warnings.warn(f"[data_io] stage='{stage}' requested but stage_mask absent; ignoring")
        else:
            bit = STAGE_BIT_PREFILL if stage == "prefill" else STAGE_BIT_POSTGEN
            keep &= (stage_mask & bit) != 0

    if not keep.any():
        raise ValueError(
            f"[data_io] token filter (regions={regions}, stage={stage!r}) kept 0 tokens; "
            "refusing to fall back to all tokens (that would silently substitute a different "
            "region/stage for the measured reasoning feature)"
        )
    return keep


def _tail_of_keep(keep: np.ndarray, num_answer_tokens: int | None) -> np.ndarray:
    """Restrict a boolean keep-mask to its LAST ``min(num_answer_tokens, n_kept)`` True positions.

    Isolates the *committed-answer tail*: the answer is always at the tail of the
    generated sequence and the cache preserves original token order, so the answer
    occupies the last ``min(num_answer_tokens, n_kept)`` of the currently-kept
    (THINK / post-gen) positions. ``num_answer_tokens`` is the FULL pre-cap count
    of tokens after the last ``</think>`` (from the extractor), so when it EXCEEDS
    the cached window ``k`` saturates to ``n_kept`` and the whole kept view is used
    (the cache holds only a truncated tail of a long answer — no deliberation left).

    Raises (never silently substitutes a wrong token set, mirroring ``_token_mask``)
    when the count is missing / < 1 or the incoming keep-set is empty. ``k >= 1`` is
    then guaranteed, which also sidesteps the ``pos[-0:] == whole-array`` footgun.
    """
    if num_answer_tokens is None or int(num_answer_tokens) < 1:
        raise ValueError(
            f"[data_io] answer_tail requested but num_answer_tokens={num_answer_tokens!r} "
            "is missing or < 1; refusing to substitute a different token set"
        )
    pos = np.where(keep)[0]
    if pos.size == 0:
        raise ValueError("[data_io] answer_tail: keep-set is empty before tail slicing")
    k = min(int(num_answer_tokens), int(pos.size))  # >= 1 guaranteed
    out = np.zeros_like(keep)
    out[pos[-k:]] = True
    return out


def load_reasoning(
    clip: Clip,
    mode: str = "global",
    *,
    n_slots: int = 32,
    layers: Sequence[int] | None = None,
    regions: Sequence[int] | None = None,
    stage: str = "all",
    layer_concat: bool = True,
    feature_mean: np.ndarray | None = None,
    answer_tail: bool = False,
) -> np.ndarray:
    """Load ONE cache and pool the reasoning tokens to a small feature array.

    Streaming contract: loads a single ``.pt``, pools to a small vector, frees
    it. Never holds more than one raw cache in RAM.

    Parameters
    ----------
    mode : {"global", "sequential"}
        * ``global``     -> per-layer mean-pool over tokens, then flatten.
          Returns shape ``(F,)`` with ``F = n_layers * d`` (layer-major:
          ``[layer0_d..., layer1_d..., ...]``).
        * ``sequential`` -> bin the (filtered) tokens into ``n_slots`` contiguous,
          near-equal slots and mean-pool each slot per layer. Empty slots (when
          T < n_slots) are zero. With ``layer_concat=True`` (default) returns a
          sequence ``(n_slots, F)``, ``F = n_layers * d`` (each slot = the layers
          concatenated) — ready for a tiny attention/transformer head. With
          ``layer_concat=False`` returns ``(n_layers, n_slots, d)``.
    layers : subset of tap-layer indices to keep (default: all).
    regions : keep only these region codes (e.g. ``(REGION_THINK,)`` to isolate
        the generated reasoning). Default: all tokens.
    stage : {"all","prefill","postgen"} token-view filter via stage_mask.
    feature_mean : optional per-feature mean (shape ``(F,)``) to subtract AFTER
        pooling — pass the mean fit on the TRAIN fold only (see ``fit_mean``).
        Broadcasts over the last axis for both modes.
    answer_tail : if True, after the region/stage filter keep ONLY the committed
        answer tail = the LAST ``min(num_answer_tokens, n_kept)`` kept positions
        (see ``_tail_of_keep``). Pair with ``regions=(REGION_THINK,)`` and
        ``stage="postgen"`` to isolate the generated answer and never re-grab the
        prefill reasoning stub. Raises if the cache lacks ``num_answer_tokens``.

    Notes
    -----
    ``d_vlm`` and ``n_tap`` come from the cache; nothing is hard-coded.
    """
    rec = _load_cache(clip.cache_path)
    hidden = _to_f32_np(rec["hidden"])  # [L, T, d] float32
    L, T, d = hidden.shape

    token_region = _int_np(rec["token_region"]) if rec.get("token_region") is not None else None
    stage_mask = _int_np(rec["stage_mask"]) if rec.get("stage_mask") is not None else None
    if token_region is not None and token_region.shape[0] != T:
        token_region = None
    if stage_mask is not None and stage_mask.shape[0] != T:
        stage_mask = None

    num_answer = None
    if answer_tail:
        na = rec.get("num_answer_tokens")
        num_answer = int(na) if na is not None else None

    # ---- token filtering ------------------------------------------------- #
    keep = _token_mask(T, token_region, stage_mask, regions, stage)
    if answer_tail:
        keep = _tail_of_keep(keep, num_answer)
    hidden = hidden[:, keep, :]  # [L, T', d]

    # ---- layer selection ------------------------------------------------- #
    if layers is not None:
        lidx = [int(i) for i in layers]
        hidden = hidden[lidx, :, :]

    # free the raw record ASAP
    del rec

    if mode == "global":
        pooled = hidden.mean(axis=1)  # [L, d]
        out = pooled.reshape(-1).astype(np.float32)  # (L*d,)
    elif mode == "sequential":
        out = _bin_pool_sequential(hidden, n_slots, layer_concat)
    else:
        raise ValueError(f"load_reasoning: unknown mode {mode!r}")

    if feature_mean is not None:
        out = out - np.asarray(feature_mean, dtype=np.float32)
    return out.astype(np.float32, copy=False)


def load_reasoning_variants(
    clip: Clip,
    *,
    n_slots: int = 32,
    layers: Sequence[int] | None = None,
) -> dict:
    """Load ONE cache and derive EVERY region-isolated reasoning view in a single pass.

    IO (~91 MB per ``.pt`` on cephfs) is the only real cost, so this reads the cache
    exactly once and slices the single in-RAM ``hidden`` tensor for all three views —
    calling :func:`load_reasoning` per variant would re-read the same file 6×. The
    masks reuse :func:`_token_mask` / :func:`_tail_of_keep` so behaviour is identical
    to the single-variant path.

    Views (each returned as a global ``[L*d]`` mean-pool AND an order-preserving
    sequential ``[n_slots, L*d]`` bin-pool):

    * ``reasoning``        — ALL cached tokens (image + instruction + think), the
      original all-token block kept for direct comparison to the prior probe.
    * ``reasoning_think``  — THINK tokens only (``regions=(REGION_THINK,)``,
      ``stage="all"``), which drops the image/instruction re-encoding that overlaps
      the ``first`` baseline (confound #1: redundancy).
    * ``reasoning_answer`` — the committed-answer tail: the last
      ``min(num_answer_tokens, n_postgen_think)`` tokens of the THINK ∩ post-gen
      view (``regions=(REGION_THINK,)``, ``stage="postgen"`` so the ~16-token
      prefill reasoning stub can never enter the tail).

    Also returns per-clip meta used by the report:
      ``num_answer_tokens`` (full pre-cap count), ``n_think`` (all-view THINK count),
      ``n_postgen_think`` (post-gen THINK count), ``n_answer`` (tail length used),
      ``answer_differs`` (``n_answer < n_postgen_think`` → the answer tail is a STRICT
      sub-slice, so it genuinely differs from the whole think block), and
      ``answer_truncated`` (``num_answer_tokens > n_postgen_think`` → the true answer
      overflowed the cached window; ``reasoning_answer`` is then a truncated lower
      bound with no deliberation left).

    A single failed clip (unreadable cache, no THINK / post-gen tokens, missing
    ``num_answer_tokens``) raises so the caller drops it from ALL variants at once,
    keeping every downstream array row-aligned. ``d_vlm`` / ``n_tap`` come from the
    cache; nothing is hard-coded.
    """
    rec = _load_cache(clip.cache_path)
    hidden_full = _to_f32_np(rec["hidden"])  # [L, T, d]
    L, T, d = hidden_full.shape

    token_region = _int_np(rec["token_region"]) if rec.get("token_region") is not None else None
    stage_mask = _int_np(rec["stage_mask"]) if rec.get("stage_mask") is not None else None
    if token_region is not None and token_region.shape[0] != T:
        token_region = None
    if stage_mask is not None and stage_mask.shape[0] != T:
        stage_mask = None
    # Fail loud (drop the clip) rather than let a per-cache missing/mismatched tag
    # silently no-op the region/stage filter: without token_region the THINK filter
    # keeps ALL tokens (reasoning_think -> reasoning); without stage_mask the postgen
    # filter keeps all THINK, so the answer tail can re-grab the prefill reasoning stub.
    if token_region is None:
        raise ValueError(
            f"[data_io] {clip.clip_id}: token_region absent/mismatched; cannot isolate "
            "THINK / answer views (need a v2 cache)"
        )
    if stage_mask is None:
        raise ValueError(
            f"[data_io] {clip.clip_id}: stage_mask absent/mismatched; cannot isolate the "
            "post-gen answer tail (need a v2 cache)"
        )
    na = rec.get("num_answer_tokens")
    num_answer = int(na) if na is not None else None
    del rec

    if layers is not None:
        lidx = [int(i) for i in layers]
        hidden_full = hidden_full[lidx, :, :]

    # ---- keep-masks for the three variants (raise -> clip dropped) -------- #
    all_keep = _token_mask(T, token_region, stage_mask, None, "all")
    think_keep = _token_mask(T, token_region, stage_mask, (REGION_THINK,), "all")
    answer_base = _token_mask(T, token_region, stage_mask, (REGION_THINK,), "postgen")
    answer_keep = _tail_of_keep(answer_base, num_answer)

    n_think = int(think_keep.sum())
    n_postgen_think = int(answer_base.sum())
    n_answer = int(answer_keep.sum())

    def _global(mask: np.ndarray) -> np.ndarray:
        return hidden_full[:, mask, :].mean(axis=1).reshape(-1).astype(np.float32)

    def _seq(mask: np.ndarray) -> np.ndarray:
        return _bin_pool_sequential(hidden_full[:, mask, :], n_slots, True)

    return {
        "reasoning_global": _global(all_keep),
        "reasoning_think_global": _global(think_keep),
        "reasoning_answer_global": _global(answer_keep),
        "reasoning_seq": _seq(all_keep),
        "reasoning_think_seq": _seq(think_keep),
        "reasoning_answer_seq": _seq(answer_keep),
        "num_answer_tokens": int(num_answer) if num_answer is not None else 0,
        "n_think": n_think,
        "n_postgen_think": n_postgen_think,
        "n_answer": n_answer,
        # STRICT sub-slice -> reasoning_answer != the whole think block for this clip
        "answer_differs": bool(n_answer < n_postgen_think),
        # true answer overflowed the cached post-gen window -> truncated lower bound
        "answer_truncated": bool(num_answer is not None and int(num_answer) > n_postgen_think),
    }


def _bin_pool_sequential(hidden: np.ndarray, n_slots: int, layer_concat: bool) -> np.ndarray:
    """Bin the token axis of ``hidden`` [L, T, d] into ``n_slots`` mean-pooled slots.

    Contiguous near-equal bins preserve reasoning ORDER (needed for the
    global-vs-sequential test). Empty bins (T < n_slots) -> zeros.
    Returns ``(n_slots, L*d)`` if ``layer_concat`` else ``(L, n_slots, d)``.
    """
    L, T, d = hidden.shape
    slots = np.zeros((L, n_slots, d), dtype=np.float32)  # [L, S, d]
    if T > 0:
        # np.array_split gives contiguous, near-equal, order-preserving bins.
        bins = np.array_split(np.arange(T), n_slots)
        for s, b in enumerate(bins):
            if b.size:
                slots[:, s, :] = hidden[:, b, :].mean(axis=1)
    if layer_concat:
        # -> [S, L, d] -> [S, L*d]  (each slot carries all layers concatenated)
        return np.transpose(slots, (1, 0, 2)).reshape(n_slots, L * d).astype(np.float32)
    return slots


def iter_reasoning(
    clips: Iterable[Clip], mode: str = "global", **kw
) -> Iterator[tuple[Clip, np.ndarray]]:
    """Stream ``(clip, pooled_features)`` one cache at a time.

    Convenience wrapper so the probe module can build a stacked feature matrix
    without ever holding more than one raw cache in RAM. Unreadable caches are
    warned about and skipped.
    """
    for clip in clips:
        try:
            yield clip, load_reasoning(clip, mode=mode, **kw)
        except Exception as exc:  # noqa: BLE001 - probe util, best-effort
            warnings.warn(f"[data_io] iter_reasoning skipping {clip.clip_id}: {exc}")


# --------------------------------------------------------------------------- #
# Per-fold mean-centering helpers (fit on TRAIN fold only -> no leakage)
# --------------------------------------------------------------------------- #
def fit_mean(x_train: np.ndarray) -> np.ndarray:
    """Fit a per-feature mean over the last axis of a TRAIN-fold feature array.

    Works for both global (``[N, F]``) and sequential (``[N, S, F]``) stacks:
    all leading axes are averaged, returning shape ``(F,)``. Removes Qwen's
    "massive activations" without leaking test statistics.
    """
    x = np.asarray(x_train, dtype=np.float32)
    return x.reshape(-1, x.shape[-1]).mean(axis=0).astype(np.float32)


def center(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Subtract a fitted per-feature ``mean`` (broadcast over the last axis)."""
    return (np.asarray(x, dtype=np.float32) - np.asarray(mean, dtype=np.float32)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Label-free token pooling hooks (Lever A).
# --------------------------------------------------------------------------- #
# Pooling is a per-clip, LABEL-FREE reduction of a clip's OWN tokens (no fitted
# statistic), so it can be computed once, outside cross-validation, and CANNOT
# leak. It therefore lives here (the cache-IO module) rather than in the CV
# driver. GEOMETRY transforms (whiten / drop-top-PC / drop-massive-dims) are
# DELIBERATELY NOT here: they fit a TRAIN-fold covariance and must be re-fit
# per-fold inside the CV loop (lever_a_sweep._make_geom) to stay leakage-free.
#
# Menu (each maps kept tokens [L, Tk, d] -> a pooled [L, d]):
#   mean         — per-layer mean over kept tokens (the established v2 path).
#   last         — the LAST kept token (last-generated; under a causal mask it has
#                  attended to the whole span, so >= mean, NV-Embed arXiv:2405.17428).
#   summary_slot — PromptEOL-style compression slot (arXiv:2307.16645). Without a
#                  re-extracted trailing summary token, the closest label-free proxy
#                  on a FROZEN cache is the last kept token, so it aliases `last`
#                  here; a true summary slot needs Lever B re-extraction.
#   max          — per-dim max over kept tokens.
#   mean_nolead  — mean EXCLUDING the first ``drop_lead`` kept positions. On the
#                  ``reasoning_all`` region (which begins at the absolute BOS/image
#                  token) this is a genuine attention-sink / BOS exclusion test
#                  (arXiv:2309.17453); on THINK/answer regions (whose leading token
#                  is NOT the absolute sink) it instead drops the leading
#                  prefill/deliberation stub — still useful, but not a sink test.
POOLINGS: tuple[str, ...] = ("mean", "last", "max", "mean_nolead", "summary_slot")


def pool_tokens(hidden: np.ndarray, pooling: str, drop_lead: int = 4) -> np.ndarray:
    """Reduce kept tokens ``hidden`` [L, Tk, d] -> pooled [L, d] (order preserved).

    LABEL-FREE and per-clip: no fitted statistic, nothing to leak. ``drop_lead`` is
    only consulted by ``mean_nolead`` and always keeps >= 1 token. An empty token
    set (Tk == 0) returns zeros so a degenerate region never raises here (the
    caller's mask logic decides whether to drop the clip).
    """
    L, Tk, d = hidden.shape
    if Tk == 0:
        return np.zeros((L, d), dtype=np.float32)
    if pooling == "mean":
        return hidden.mean(axis=1).astype(np.float32)
    if pooling in ("last", "summary_slot"):
        return hidden[:, -1, :].astype(np.float32)
    if pooling == "max":
        return hidden.max(axis=1).astype(np.float32)
    if pooling == "mean_nolead":
        j = min(max(int(drop_lead), 0), Tk - 1)  # always keep >= 1 token
        return hidden[:, j:, :].mean(axis=1).astype(np.float32)
    raise ValueError(f"unknown pooling {pooling!r}")


# --------------------------------------------------------------------------- #
# CLI: quick sanity dump (counts per split + inferred dims + one pooled shape).
# --------------------------------------------------------------------------- #
def _main() -> None:
    import argparse
    import json
    from collections import Counter

    ap = argparse.ArgumentParser(description="data_io sanity dump for the decodability probe")
    ap.add_argument("--gt-base", default=DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT)
    ap.add_argument("--require-cache", action="store_true", default=True)
    ap.add_argument("--no-require-cache", dest="require_cache", action="store_false")
    args = ap.parse_args()

    clips = list_clips(args.gt_base, args.cache_root, require_cache=args.require_cache)
    by_split = Counter(c.split for c in clips)
    by_family = Counter(c.family for c in clips)
    summary = {
        "n_clips": len(clips),
        "by_split": dict(by_split),
        "n_families": len(by_family),
        "example_clip_ids": [c.clip_id for c in clips[:3]],
    }
    if clips:
        summary["inferred_dims"] = infer_dims(clips)
        g = load_reasoning(clips[0], mode="global")
        s = load_reasoning(clips[0], mode="sequential", n_slots=32)
        summary["global_shape"] = list(g.shape)
        summary["sequential_shape"] = list(s.shape)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    _main()
