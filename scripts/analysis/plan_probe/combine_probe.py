#!/usr/bin/env python
"""Merge sharded probe results into the PF-0 selection or the final verdict.

Permutation draws are exchangeable, so pooling the slices produced by ``run_probe_shard.py``
gives exactly the statistic a single sequential process would have computed. Every shard also
recomputes the same observed ``s_raw``, which is used as a consistency check: if shards
disagree on it, they were run against different features or settings and the merge is refused.

Usage:
    python combine_probe.py --shards DIR --mode pf0   --out pf0.json
    python combine_probe.py --shards DIR --mode tests --pf0 pf0.json --out results.json
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from think_gen import planprobe as C
from think_gen.planprobe import stats

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=Path, required=True, help="dir of shard JSONs")
    p.add_argument("--mode", choices=("pf0", "tests"), required=True)
    p.add_argument("--pf0", type=Path, default=None, help="pf0.json, required for --mode tests")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def load_groups(shard_dir: Path, stage: str) -> dict[tuple, dict[str, Any]]:
    """Group shard files by their logical cell and pool the null draws.

    Args:
        shard_dir: Directory of shard JSONs.
        stage: ``pf0`` or ``test``.

    Returns:
        Mapping of cell key to ``{s_raw, null, ...}``.

    Raises:
        SystemExit: If shards of one cell disagree on the observed statistic.
    """
    groups: dict[tuple, dict[str, Any]] = defaultdict(
        lambda: {"null": [], "s_raw": None, "shards": 0}
    )
    for f in sorted(shard_dir.glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("stage") != stage:
            continue
        key = (d["centering"], d["rank"]) if stage == "pf0" else (d["which"], d["label"])
        g = groups[key]
        if g["s_raw"] is None:
            g["s_raw"] = d["s_raw"]
            g["n"] = d["n"]
            g["n_families"] = d["n_families"]
            g["per_clip"] = d["per_clip"]
            g["rank"] = d["rank"]
            g["centering"] = d["centering"]
        else:
            # RELATIVE tolerance, not absolute. Shards run on different CPU nodes with
            # different SIMD widths and thread counts, so BLAS reduction order differs and the
            # SVD/PLS deflation chain lands ~1e-7 relative apart (measured: 8.8e-08 to
            # 2.8e-07). An absolute 1e-9 bound flagged that as a config mismatch. A REAL
            # difference — wrong rank, centering, or features — moves the statistic by 1e-2 or
            # more, so 1e-5 relative sits ~100x above the numerical floor and ~1000x below any
            # difference worth catching.
            denom = max(abs(g["s_raw"]), abs(d["s_raw"]), 1e-12)
            if abs(g["s_raw"] - d["s_raw"]) / denom > 1e-5:
                raise SystemExit(
                    f"shards of cell {key} disagree on the observed statistic "
                    f"({g['s_raw']} vs {d['s_raw']}, relative "
                    f"{abs(g['s_raw'] - d['s_raw']) / denom:.2e}) — they were not run on "
                    "identical inputs"
                )
            # Average the shards' observed values so the reported statistic does not depend
            # on which shard happened to be read first.
            g["s_raw_samples"] = g.get("s_raw_samples", [g["s_raw"]]) + [d["s_raw"]]
            g["s_raw"] = sum(g["s_raw_samples"]) / len(g["s_raw_samples"])
        g["null"].extend(d["null"])
        g["shards"] += 1
    return groups


def summarise(g: dict[str, Any], label: str) -> dict[str, Any]:
    """Standardise one pooled cell against its own permutation null."""
    null = np.asarray(g["null"], dtype=float)
    s_hat, z = stats.standardize(g["s_raw"], null)
    return {
        "name": label,
        "s_raw": g["s_raw"],
        "s_hat": s_hat,
        "z": z,
        "p": stats.p_one_sided(g["s_raw"], null),
        "sigma": float(null.std(ddof=1)) if null.size > 1 else 0.0,
        "n_perm": int(null.size),
        "n": g["n"],
        "n_families": g["n_families"],
        "rank": g["rank"],
        "centering": g["centering"],
    }


def verdict(a_pass: bool, z_b: float, z_c_eff: float, certifiable: bool) -> str:
    """Map outcomes onto the preregistered decision cell."""
    if not a_pass:
        return "C1 — instrument invalid; no decision"
    b_pos, c_pos = z_b >= 2.0, z_c_eff >= 2.0
    if not b_pos and not c_pos:
        tail = "certified" if certifiable else "NOT certifiable"
        return f"C2 [VLM] — no blind future information ({tail}); do NOT enter Phase 2"
    if not b_pos and c_pos:
        return "C3 [PHASE2-DISTILL] — oracle-like semantics; Phase 2 with a distillation objective"
    if b_pos and not c_pos:
        return (
            "C4 [PHASE2-INTERFACE] — future info, not oracle-shaped; Phase 2 on direct prediction"
        )
    return (
        "C5 [PHASE2-INTERFACE + PHASE2-DISTILL] — future plan information present and oracle-like"
    )


def main() -> None:
    """Combine shards; select rank for PF-0, or emit the final verdict for the tests."""
    args = parse_args()

    if args.mode == "pf0":
        groups = load_groups(args.shards, "pf0")
        if not groups:
            raise SystemExit(f"no pf0 shards found under {args.shards}")
        lattice = []
        for (center, rank), g in sorted(groups.items()):
            s = summarise(g, f"pf0::{center}::rank{rank}")
            lattice.append(s)
            logger.info(
                "  PF-0 %-12s rank=%-3d s_hat=%+.4f z=%+.2f  (%d draws, %d shards)",
                center,
                rank,
                s["s_hat"],
                s["z"],
                s["n_perm"],
                g["shards"],
            )
        best = max(lattice, key=lambda d: d["z"])
        passed = bool(best["z"] >= C.GATE_A_SIGMA)
        out = {
            "lattice": lattice,
            "rank": best["rank"],
            "centering": best["centering"],
            "z": best["z"],
            "passed": passed,
            "gate_sigma": C.GATE_A_SIGMA,
        }
        args.out.write_text(json.dumps(out, indent=2))
        logger.info(
            "\nPF-0 selected rank=%d centering=%s (z=%.2f) -> %s",
            best["rank"],
            best["centering"],
            best["z"],
            "PASS" if passed else "FAIL (STOP: instrument cannot see a perfect source)",
        )
        if not passed:
            raise SystemExit(2)
        return

    pf0 = json.loads(args.pf0.read_text()) if args.pf0 else {}
    groups = load_groups(args.shards, "test")
    by_which = {k[0]: summarise(g, k[1]) for k, g in groups.items()}
    missing = [w for w in ("A", "B", "C", "sham") if w not in by_which]
    if missing:
        raise SystemExit(f"missing test shards for {missing}")

    a, bt, ct, cs = by_which["A"], by_which["B"], by_which["C"], by_which["sham"]
    for k in ("A", "B", "C", "sham"):
        s = by_which[k]
        logger.info(
            "Test %-5s s_hat=%+.4f z=%+.2f p=%.4f  (%d draws)",
            k,
            s["s_hat"],
            s["z"],
            s["p"],
            s["n_perm"],
        )

    # Test C counts only if it beats its sham: otherwise the "signal" is the shared
    # prompt/first-frame structure both arms see, not blind->oracle correspondence.
    c_gap = ct["s_hat"] - cs["s_hat"]
    c_survives = bool(ct["z"] >= 2.0 and c_gap > 0 and ct["s_hat"] > 2.0 * max(cs["s_hat"], 0.0))
    logger.info(
        "C - C_sham = %+.4f -> Test C %s the sham",
        c_gap,
        "SURVIVES" if c_survives else "does NOT survive",
    )

    a_pass = a["z"] >= C.GATE_A_SIGMA
    cert = stats.equivalence_certifiable(bt["s_hat"], bt["sigma"], a["s_hat"], f=0.25)
    v = verdict(a_pass, bt["z"], ct["z"] if c_survives else 0.0, cert["certifiable"])

    results = {
        "pf0": pf0,
        "test_A": a,
        "test_B": bt,
        "test_C": ct,
        "test_C_sham": cs,
        "test_C_sham_gap": {"gap": c_gap, "c_survives_sham": c_survives},
        "equivalence": cert,
        "verdict": v,
    }
    args.out.write_text(json.dumps(results, indent=2))
    logger.info("\n%s\nVERDICT: %s\n%s", "=" * 72, v, "=" * 72)
    if not a_pass:
        logger.info("Test A did not clear the validity gate — nothing downstream is interpretable.")
    elif bt["z"] < 2.0 and not cert["certifiable"]:
        logger.info(
            "Blind is not significant, but the null is NOT certifiable (oracle reached %.1f "
            "sigma, %.1f required at f=0.25). Report as 'not certifiable', never as "
            "'no information'.",
            cert["oracle_sigma_achieved"],
            cert["required_oracle_sigma"],
        )
    logger.info("results -> %s", args.out)


if __name__ == "__main__":
    main()
