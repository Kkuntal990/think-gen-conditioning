"""Raw hidden states → the preregistered ``[taps x 8 bins x 64]`` representation.

Pipeline, in order: locate the committed answer tail from token IDs → split it into 8
relative-position bins → mean-pool per (tap, bin) → subtract the training-fold mean and
RMS-normalise per layer → apply one fixed seeded random projection.

Two design points carry most of the weight:

* **Token IDs, never text.** The answer boundary is found by searching for ``</think>`` in
  the *generated* span. Re-tokenizing stored text is demonstrably lossy here (a cached
  answer begins ``"\\n\\nFinal Frame:"`` where the JSONL, post-strip, begins
  ``"Final Frame:"``), so text is provenance only and never a feature.
* **The projection is fit-free.** It is a seeded draw, identical across folds and arms, so
  it cannot leak test rows into training. Everything that *is* data-dependent
  (:class:`FoldNorm`) is fit on training rows only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from think_gen import planprobe as C

_CLAUSE_MARKERS = ("FINAL FRAME", "KEY STEPS", "SUMMARY")


@dataclass
class AnswerSpan:
    """Where the committed answer lives inside the generated span.

    Attributes:
        start: First answer token index within the generated span.
        end: One past the last non-special answer token.
        closed: Whether ``</think>`` was found (a committed answer exists).
        n_tokens: ``end - start``.
        n_stripped_specials: Trailing special tokens removed (retires the EOS ambiguity).
        hit_gen_cap: Generation stopped at ``max_new_tokens``.
        answer_truncated: Closed but the answer ran into the cap.
        clause_flags: Presence of each output-schema header, for threat-T6 diagnostics.
    """

    start: int
    end: int
    closed: bool
    n_tokens: int
    n_stripped_specials: int
    hit_gen_cap: bool
    answer_truncated: bool
    clause_flags: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the per-clip record."""
        return asdict(self)


def locate_answer_span(
    gen_ids: Sequence[int],
    *,
    think_close_id: int = C.THINK_CLOSE_ID,
    special_ids: Sequence[int] = (),
    hit_gen_cap: bool = False,
    answer_text: str = "",
) -> AnswerSpan:
    """Find the committed answer tail from generated token IDs.

    Args:
        gen_ids: Generated token IDs only (prompt already stripped).
        think_close_id: Id of ``</think>``; resolve at runtime, this is the fallback.
        special_ids: Tokenizer special ids to strip from the tail.
        hit_gen_cap: Whether generation stopped at the token cap.
        answer_text: Decoded answer, used ONLY for clause-presence diagnostics.

    Returns:
        The located :class:`AnswerSpan`. When ``</think>`` is absent the span is empty and
        ``closed`` is False — such clips are flagged, never silently pooled.
    """
    ids = list(gen_ids)
    upper = answer_text.upper()
    flags = {m: (m in upper) for m in _CLAUSE_MARKERS}

    close_at = -1
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] == think_close_id:
            close_at = i
            break
    if close_at < 0:
        return AnswerSpan(0, 0, False, 0, 0, hit_gen_cap, False, flags)

    start = close_at + 1
    specials = set(special_ids)
    end = len(ids)
    stripped = 0
    while end > start and ids[end - 1] in specials:
        end -= 1
        stripped += 1
    return AnswerSpan(
        start=start,
        end=end,
        closed=True,
        n_tokens=max(0, end - start),
        n_stripped_specials=stripped,
        hit_gen_cap=hit_gen_cap,
        answer_truncated=bool(hit_gen_cap and end == len(ids)),
        clause_flags=flags,
    )


def bin_edges(n: int, n_bins: int = C.N_BINS) -> list[np.ndarray]:
    """Split ``n`` positions into ``n_bins`` contiguous relative-position bins.

    Answers vary in length and can be shorter than the bin count, so the rule must be total.
    Bins are never empty: with ``n < n_bins`` the available tokens are spread and the
    remaining bins repeat the last token, which keeps the feature shape fixed rather than
    emitting ragged arrays that would silently break the design matrix.

    Args:
        n: Number of answer tokens.
        n_bins: Number of bins.

    Returns:
        ``n_bins`` arrays of token indices, each non-empty. Empty list semantics for
        ``n == 0`` are handled by the caller, which excludes such clips.
    """
    if n <= 0:
        return [np.zeros(0, dtype=int) for _ in range(n_bins)]
    if n < n_bins:
        out = [np.array([min(i, n - 1)], dtype=int) for i in range(n_bins)]
        return out
    cuts = np.linspace(0, n, n_bins + 1).astype(int)
    return [np.arange(cuts[i], max(cuts[i + 1], cuts[i] + 1)) for i in range(n_bins)]


def pool_answer_bins(hidden_ans: np.ndarray, n_bins: int = C.N_BINS) -> np.ndarray:
    """Mean-pool answer tokens into fixed relative-position bins.

    Args:
        hidden_ans: ``[n_taps, n_answer_tokens, d]`` hidden states over the answer span.
        n_bins: Number of bins.

    Returns:
        ``[n_taps, n_bins, d]`` pooled states.

    Raises:
        ValueError: If the answer span is empty (caller must exclude those clips).
    """
    if hidden_ans.ndim != 3:
        raise ValueError(f"expected [taps, tokens, d], got {hidden_ans.shape}")
    n_taps, n_tok, d = hidden_ans.shape
    if n_tok == 0:
        raise ValueError("empty answer span; exclude this clip rather than pooling it")
    out = np.empty((n_taps, n_bins, d), dtype=np.float32)
    for b, idx in enumerate(bin_edges(n_tok, n_bins)):
        out[:, b, :] = hidden_ans[:, idx, :].astype(np.float32).mean(axis=1)
    return out


def build_rp(seed: int = C.RP_SEED, d_in: int = C.D_VLM, k: int = C.RP_DIM) -> np.ndarray:
    """The fixed seeded random projection, shared across every layer, bin, fold and arm.

    Fit-free by construction: a seeded Gaussian draw scaled by ``1/sqrt(k)``. Because it
    depends on no data it cannot leak test rows into training, which is why it is the one
    transform allowed outside the fold loop. One shared matrix (not one per layer) keeps
    layers in a common space so layer-to-layer innovations remain meaningful.

    Args:
        seed: Frozen seed.
        d_in: Input width.
        k: Output width.

    Returns:
        ``[d_in, k]`` projection matrix.
    """
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((d_in, k)) / np.sqrt(k)).astype(np.float32)


@dataclass
class FoldNorm:
    """Per-layer centering + RMS scale, fit on training rows only.

    Attributes:
        mu: ``[n_taps, d]`` training-fold mean per layer.
        scale: ``[n_taps]`` RMS per layer, floored away from zero.
    """

    mu: np.ndarray
    scale: np.ndarray

    def apply(self, pooled: np.ndarray) -> np.ndarray:
        """Center and scale pooled states.

        Args:
            pooled: ``[n, n_taps, n_bins, d]``.

        Returns:
            Normalised array of the same shape.
        """
        out = pooled.astype(np.float32) - self.mu[None, :, None, :]
        return out / self.scale[None, :, None, None]

    def to_dict(self) -> dict[str, Any]:
        """Serialise shapes and scales for provenance (not the full mean)."""
        return {"mu_shape": list(self.mu.shape), "scale": self.scale.tolist()}


def fit_fold_norm(pooled_train: np.ndarray) -> FoldNorm:
    """Fit per-layer mean and RMS on training rows.

    Qwen carries "massive activations" whose per-layer scale differs by orders of
    magnitude; without this the projection is dominated by a handful of channels.

    Args:
        pooled_train: ``[n_train, n_taps, n_bins, d]``.

    Returns:
        The fitted :class:`FoldNorm`.
    """
    x = pooled_train.astype(np.float32)
    mu = x.mean(axis=(0, 2))
    centered = x - mu[None, :, None, :]
    scale = np.sqrt((centered**2).mean(axis=(0, 2, 3)))
    return FoldNorm(mu=mu, scale=np.maximum(scale, 1e-6))


def project(normed: np.ndarray, rp: np.ndarray) -> np.ndarray:
    """Apply the random projection and flatten to a design matrix.

    Args:
        normed: ``[n, n_taps, n_bins, d]``.
        rp: ``[d, k]`` from :func:`build_rp`.

    Returns:
        ``[n, n_taps * n_bins * k]`` features.
    """
    n = normed.shape[0]
    return (normed @ rp).reshape(n, -1)
