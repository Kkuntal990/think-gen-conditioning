"""Frozen constants for the Phase-1 hidden-state presence probe.

Phase 1 asks one question and involves no Wan: **does a one-frame (blind) VLM encode
future-state information in its hidden states at all?** See
``docs/hidden-state-probe-prereg.md``. Everything here is preregistered — changing a value
after sealing ``PREREG.json`` is a protocol violation to be logged in ``experiments.md``,
not a refinement.

``PLS_RANK`` and ``TARGET_CENTERING`` are deliberately ``None``: they are selected by the
PF-0 ceiling calibration from a predeclared lattice, using only baseline/target/synthetic-
source data, **before any arm data is touched**. Fixing rank at 8 (the original spec) was
measured to preregister a guaranteed failure — a perfect source scores below the design's
own detection threshold at that rank.
"""

from __future__ import annotations

ANALYSIS_SCHEMA_VERSION = 1

# --- model / generation identity (every field enters the parity hash) -------------------
QWEN_MODEL_ID = "Qwen/Qwen3-VL-8B-Thinking"
QWEN_REVISION = "92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b"
DTYPE = "bfloat16"
TEMPERATURE, TOP_P, TOP_K = 0.6, 0.95, 20
MAX_NEW_TOKENS = 3072
THINKING_BUDGET = 512
REASONING_PARSER = "qwen3"
FRAME_MAX_SIDE = 0  # 0 = native resolution
THINK_CLOSE_ID = 151668  # </think>; resolved at runtime, this is the fallback

# --- representation ---------------------------------------------------------------------
N_TAPS, N_BINS = 8, 8
D_VLM = 4096  # NOT 2560 — that is the retired Qwen3-VL-4B path
TAP_LAYERS: tuple[int, ...] = (0, 5, 10, 15, 21, 26, 31, 36)  # multi_with_final, 36 layers
RP_SEED, RP_DRAW_W, RP_DIM = 20260802, 256, 64

# --- statistics -------------------------------------------------------------------------
# logspace(-2, 6, 17) as a literal tuple: this module must stay import-light so the test
# suite runs on a laptop without numpy/torch (see CLAUDE.md).
ALPHA_GRID: tuple[float, ...] = (
    1e-2,
    10**-1.5,
    1e-1,
    10**-0.5,
    1e0,
    10**0.5,
    1e1,
    10**1.5,
    1e2,
    10**2.5,
    1e3,
    10**3.5,
    1e4,
    10**4.5,
    1e5,
    10**5.5,
    1e6,
)
N_PERM_PRIMARY, N_PERM_SWEEP, N_BOOT = 5000, 2000, 10000
OUTER_K, INNER_K = 5, 4
B_DIMS: tuple[int, int, int] = (64, 16, 5)  # dino-first PCA, siglip-prompt PCA, scalars
PRIMARY_TARGET = "delta_dino"
PRIMARY_CV = "cross_family"
GATE_A_SIGMA = 5.0  # PF-0 stop gate: halt if a perfect source cannot clear this
CERT_SIGMA: dict[float, float] = {0.25: 6.58, 0.50: 3.29}  # 1.645 / f
C_RELIABILITY_R1 = 0.40
SWEEP_M = 34

# Selected by PF-0 from these lattices; None until then, and readers must assert non-None.
PLS_RANK: int | None = None
PLS_RANK_LATTICE: tuple[int, ...] = (8, 16, 32, 64)
TARGET_CENTERING: str | None = None
TARGET_CENTERING_LATTICE: tuple[str, ...] = ("raw", "family_mean")

CHANCE_TOP1_OF_5 = 0.20

__all__ = [name for name in dir() if not name.startswith("_")]
