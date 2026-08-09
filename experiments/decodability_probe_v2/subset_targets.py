#!/usr/bin/env python
"""Subset the cached 500-clip probe targets/baselines to one approach's cached clips.

THROWAWAY research infra. REUSES the frozen DINOv2/SigLIP encodings already computed
for all 500 bench clips (``/outputs/analysis/decodability_probe/{targets.npz,
baseline_inputs.npz}``) — it NEVER re-encodes. It writes a row-subset into the
approach's ``--out-dir`` so ``run_all.py`` / ``lever_a_sweep.py`` reuse them (their
reuse guard keys off ``out_dir/targets.npz``) instead of re-encoding the 100 clips.

Alignment contract (this is the whole point)
--------------------------------------------
``run_all.py`` treats the target npz's ``clip_ids`` as the master working set and
RAISES ("stale") if any target id is absent from its clip discovery. Discovery is
``data_io.list_clips(gt_base, <approach cache_root>, require_cache=True)`` — i.e.
exactly the clips whose ``ground_truth.pt`` exists under the approach's (100-only)
cache root. So we subset the source npz to *those* ids (whatever actually extracted
successfully), in ``list_clips`` sorted order. This is robust to a handful of failed
extractions: the probe simply runs on the ids that cached.

    python subset_targets.py --gt-base /outputs/vbvr-bench \
        --cache-root /outputs/vbvr-bench/vlm_cache/qwen3vl8b-endstate \
        --src-dir /outputs/analysis/decodability_probe \
        --out-dir /outputs/analysis/decodability_probe_v2/endstate
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROBE = os.path.join(os.path.dirname(_HERE), "decodability_probe")
sys.path.insert(0, _PROBE)

import data_io  # noqa: E402


def _subset_npz(src: Path, wanted_order: list[str]) -> dict:
    """Load a probe npz and return its rows reduced to ``wanted_order`` (that exact order)."""
    z = np.load(src, allow_pickle=True)
    ids = [str(x) for x in z["clip_ids"]]
    pos = {cid: i for i, cid in enumerate(ids)}
    missing = [cid for cid in wanted_order if cid not in pos]
    if missing:
        raise SystemExit(
            f"[subset_targets] {len(missing)} cached clip(s) have no row in {src.name} "
            f"(e.g. {missing[:3]}); the source npz predates these clips — re-encode them "
            "into the source, or drop them from the cache root."
        )
    rows = np.array([pos[cid] for cid in wanted_order], dtype=int)
    out = {}
    for k in z.files:
        if k == "clip_ids":
            out[k] = np.array(wanted_order)  # plain <U string dtype (no object pickle)
        else:
            out[k] = np.asarray(z[k])[rows]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="subset cached probe targets to an approach's clips")
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", required=True, help="the approach's (100-only) cache root")
    ap.add_argument("--src-dir", default=data_io.DEFAULT_OUT_DIR,
                    help="dir holding the 500-clip targets.npz + baseline_inputs.npz")
    ap.add_argument("--out-dir", required=True, help="approach out-dir (probe reuses npz here)")
    args = ap.parse_args()

    src_dir, out_dir = Path(args.src_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("targets.npz", "baseline_inputs.npz"):
        if not (src_dir / fn).is_file():
            raise SystemExit(f"[subset_targets] source {src_dir / fn} missing")

    # exactly the clips run_all will discover on this cache root, in its sorted order
    clips = data_io.list_clips(args.gt_base, args.cache_root, require_cache=True)
    wanted = [c.clip_id for c in clips]  # already clip_id-sorted by list_clips
    if not wanted:
        raise SystemExit(
            f"[subset_targets] no cached clips under {args.cache_root}; run extraction first"
        )

    tgt = _subset_npz(src_dir / "targets.npz", wanted)
    base = _subset_npz(src_dir / "baseline_inputs.npz", wanted)
    # both must carry the identical clip order run_all asserts
    assert list(tgt["clip_ids"]) == list(base["clip_ids"]) == wanted

    np.savez_compressed(out_dir / "targets.npz", **tgt)
    np.savez_compressed(out_dir / "baseline_inputs.npz", **base)
    print(f"[subset_targets] wrote {len(wanted)}-clip targets.npz + baseline_inputs.npz "
          f"to {out_dir} (source={src_dir})", flush=True)


if __name__ == "__main__":
    main()
