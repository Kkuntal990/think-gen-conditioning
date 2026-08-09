"""Cross-validation splits and permutation index tables.

Two complementary schemes, both grouped by generator family:

* **cross_family** — 5-fold GroupKFold over the 100 families. Train on 80, evaluate on 20
  unseen. Tests information that generalises across tasks. This is the primary scheme.
* **within_family** — leave-one-of-five-out. Family identity is known to the probe, so it
  must distinguish *instance-specific* outcomes. More sensitive, and the right null for
  retrieval: chance top-1 among 5 same-family clips is 0.20.

The effective sample size is **100 families, not 500 clips** — every statistic here treats
the family as the unit, because the 5 clips of a family share a generator, task and
difficulty (measured ICC of VBVR per-clip deltas: 0.38).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterator, Sequence

import numpy as np


def group_kfold(families: Sequence[str], k: int = 5, seed: int = 0) -> list[np.ndarray]:
    """Partition row indices into ``k` folds that never split a family.

    Args:
        families: Family label per row.
        k: Number of folds.
        seed: Shuffle seed for family assignment.

    Returns:
        ``k`` arrays of test-row indices.
    """
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        by_fam[f].append(i)
    fams = sorted(by_fam)
    rng = np.random.default_rng(seed)
    rng.shuffle(fams)
    folds: list[list[int]] = [[] for _ in range(k)]
    # Round-robin keeps fold sizes balanced when families have unequal clip counts.
    for j, f in enumerate(fams):
        folds[j % k].extend(by_fam[f])
    return [np.array(sorted(f), dtype=int) for f in folds]


def iter_splits(
    families: Sequence[str], k: int = 5, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_idx, test_idx)`` for each cross-family fold.

    Args:
        families: Family label per row.
        k: Number of folds.
        seed: Shuffle seed.

    Yields:
        Index arrays for train and test rows.
    """
    n = len(families)
    for test in group_kfold(families, k=k, seed=seed):
        mask = np.ones(n, dtype=bool)
        mask[test] = False
        yield np.flatnonzero(mask), test


def leave_one_in_family(families: Sequence[str]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-clip-out *within* each family, pooled across families per position.

    Args:
        families: Family label per row.

    Yields:
        ``(train_idx, test_idx)`` where test holds one clip from every family.
    """
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        by_fam[f].append(i)
    depth = max(len(v) for v in by_fam.values())
    n = len(families)
    for pos in range(depth):
        test = [v[pos] for v in by_fam.values() if pos < len(v)]
        mask = np.ones(n, dtype=bool)
        mask[test] = False
        yield np.flatnonzero(mask), np.array(sorted(test), dtype=int)


def within_family_derangement(families: Sequence[str], seed: int = 0) -> np.ndarray:
    """Re-pair every row with a DIFFERENT row from its own family (no fixed points).

    This is the sham control for Test C, and it needs no extra extraction — exactly as the
    shuffled-plan control on VBVR was a free re-keying of the oracle plans. Test C asks
    whether a blind representation matches *its own* oracle representation; but the two arms
    share a task prompt and a first frame, so a match can arise from shared structure alone
    (measured: within-family top-1 reaches 0.676 from the prompt alone against 0.200 chance).
    Scoring blind against a SIBLING's oracle representation measures exactly that shared
    component, and the honest Test C effect is the gap between the two.

    Args:
        families: Family label per row.
        seed: RNG seed.

    Returns:
        ``[n_rows]`` index array where ``out[i] != i`` and ``families[out[i]] == families[i]``.
        Families of size 1 cannot be deranged and keep their own index (reported by callers).
    """
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        by_fam[f].append(i)
    rng = np.random.default_rng(seed)
    out = np.arange(len(families))
    for idx in by_fam.values():
        if len(idx) < 2:
            continue
        arr = np.array(idx)
        for _ in range(100):
            perm = rng.permutation(arr)
            if not np.any(perm == arr):
                out[arr] = perm
                break
        else:
            # Deterministic fallback: a single cycle is always a derangement for n >= 2.
            out[arr] = np.roll(arr, 1)
    return out


def within_family_permutations(families: Sequence[str], n_perm: int, seed: int = 0) -> np.ndarray:
    """Permutation table that shuffles labels only *inside* each family.

    Permuting globally would destroy family identity too, so a "significant" result could
    ride on task identity alone. Shuffling within family holds task constant and asks the
    strictly harder question: does the probe identify the *instance*?

    Args:
        families: Family label per row.
        n_perm: Number of permutation draws.
        seed: Base seed.

    Returns:
        ``[n_perm, n_rows]`` array of permuted row indices.
    """
    by_fam: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(families):
        by_fam[f].append(i)
    n = len(families)
    rng = np.random.default_rng(seed)
    table = np.empty((n_perm, n), dtype=int)
    for p in range(n_perm):
        perm = np.arange(n)
        for idx in by_fam.values():
            a = np.array(idx)
            perm[a] = rng.permutation(a)
        table[p] = perm
    return table
