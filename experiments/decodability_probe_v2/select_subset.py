#!/usr/bin/env python
"""Deterministic, family-balanced 100-clip subset of VBVR-Bench (decodability probe v2).

THROWAWAY research infra. Imports ONLY the sibling ``decodability_probe/data_io.py``
(clip discovery over the bench GT tree) + stdlib — nothing from ``src/``/``scripts/``.

Why a fixed subset
------------------
The v2 re-extraction (ENDSTATE / VLWM / OBSERVED_MOTION) runs the frozen 8B VLM on
each clip, which is the expensive step, so we probe a fixed 100-clip subset instead
of all 500. The SAME subset is used by all three approaches (identical clips ⇒ the
Δcos across approaches is directly comparable), and it must let BOTH CV schemes work:

  * cross-family GroupKFold  -> needs MANY families,
  * within-family leave-1-out -> needs >= 2 instances per family.

Selection rule (fully deterministic — no RNG)
---------------------------------------------
1. Discover every bench clip with GT present (first_frame.png + prompt.txt +
   ground_truth.mp4) via ``data_io.list_clips(require_cache=False)`` — NOT keyed to
   any existing cache, so approaches share one subset.
2. Family = ``"<split>/<task>"`` (data_io's own key). Keep only families with
   >= ``--per-family`` (default 3) instances.
3. Within each split, sort eligible families by name; take the first ``--per-family``
   instances (sorted by idx) of each; take WHOLE families in name order until the
   split's family quota is met. The two splits split the total family budget
   ``total // per_family`` as ceil / floor (In-Domain gets the ceil), so both splits
   are represented. A split short on families is topped up from the other split.
4. Emit, sorted by clip_id (the canonical order every downstream module uses):
     * ``subset_metadata.csv`` : ``video,prompt`` — the DiffSynth-style CSV the
       extractor consumes (``--metadata-csv``). ``video`` = the clip's relative
       ``<split>/<task>/<idx>/ground_truth.mp4`` (resolved under ``--base-path
       /outputs/vbvr-bench``); ``prompt`` = the clip's prompt.txt.
     * ``subset_clip_ids.json`` : the ordered clip_id list + per-family/per-split
       counts (provenance; consumed by nothing downstream — the extractor keys off
       the CSV and the probe re-discovers via require_cache on the new cache root).

Whole-family selection guarantees within-family leave-1-out has >= 2 members per
family in every retained family. Run on the cheap monitor pod (reads the PVC):

    python select_subset.py --gt-base /outputs/vbvr-bench \
        --out-dir /outputs/analysis/decodability_probe_v2 --total 100 --per-family 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

# import the sibling data_io (decodability_probe/) without packaging it
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROBE = os.path.join(os.path.dirname(_HERE), "decodability_probe")
sys.path.insert(0, _PROBE)

import data_io  # noqa: E402


def _eligible_families(clips, per_family: int) -> "OrderedDict[str, OrderedDict[str, list]]":
    """{split: {family: [clip,...]}} for families with >= per_family instances, sorted."""
    by_split: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for c in clips:
        by_split[c.split][c.family].append(c)
    out: "OrderedDict[str, OrderedDict[str, list]]" = OrderedDict()
    for split in sorted(by_split):
        fams = OrderedDict()
        for fam in sorted(by_split[split]):
            members = sorted(by_split[split][fam], key=lambda c: c.idx)
            if len(members) >= per_family:
                fams[fam] = members[:per_family]  # first `per_family` idx, sorted
        out[split] = fams
    return out


def select(clips, total: int, per_family: int):
    """Return the ordered list of selected clips per the deterministic rule."""
    elig = _eligible_families(clips, per_family)
    splits = list(elig.keys())
    fam_budget = max(1, total // per_family)  # e.g. 100 // 3 = 33 families

    # split the family budget ceil/floor across the (typically 2) splits
    quotas = {}
    per = fam_budget // max(1, len(splits))
    rem = fam_budget - per * len(splits)
    for i, s in enumerate(splits):
        quotas[s] = per + (1 if i < rem else 0)

    # take whole families per split up to its quota; carry a deficit to other splits
    picked_fams: "OrderedDict[str, list]" = OrderedDict()
    deficit = 0
    for s in splits:
        avail = list(elig[s].keys())
        want = quotas[s]
        take = avail[:want]
        picked_fams[s] = take
        deficit += max(0, want - len(take))
    # top up from any split that still has unused eligible families
    if deficit:
        for s in splits:
            if deficit <= 0:
                break
            already = set(picked_fams[s])
            extra = [f for f in elig[s].keys() if f not in already]
            add = extra[: deficit]
            picked_fams[s].extend(add)
            deficit -= len(add)

    selected = []
    for s in splits:
        for fam in picked_fams[s]:
            selected.extend(elig[s][fam])
    selected.sort(key=lambda c: c.clip_id)
    return selected, picked_fams


def main() -> None:
    ap = argparse.ArgumentParser(description="deterministic family-balanced 100-clip subset")
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--out-dir", default="/outputs/analysis/decodability_probe_v2")
    ap.add_argument("--total", type=int, default=100, help="approx total clips (whole families)")
    ap.add_argument("--per-family", type=int, default=3, help="instances kept per family (>=2)")
    args = ap.parse_args()
    if args.per_family < 2:
        raise SystemExit("--per-family must be >= 2 for within-family leave-1-out")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # require_cache=False: the subset is cache-independent so all approaches share it.
    clips = data_io.list_clips(args.gt_base, cache_root="/nonexistent",
                               require_cache=False, require_gt=True)
    if not clips:
        raise SystemExit(f"[select_subset] no GT clips found under {args.gt_base}")

    selected, picked_fams = select(clips, args.total, args.per_family)
    if not selected:
        raise SystemExit("[select_subset] selection empty; check --per-family / GT tree")

    # ---- write the extractor metadata CSV (video,prompt) ------------------- #
    csv_path = out_dir / "subset_metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "prompt"])
        for c in selected:
            video_rel = f"{c.split}/{c.task}/{c.idx}/{data_io.FN_VIDEO}"
            w.writerow([video_rel, c.read_prompt()])

    # ---- provenance json --------------------------------------------------- #
    per_split_counts = {s: len(fams) for s, fams in picked_fams.items()}
    fam_sizes = defaultdict(int)
    for c in selected:
        fam_sizes[c.family] += 1
    manifest = {
        "gt_base": args.gt_base,
        "total_requested": args.total,
        "per_family": args.per_family,
        "n_clips": len(selected),
        "n_families": len(fam_sizes),
        "families_per_split": per_split_counts,
        "clips_per_split": {
            s: sum(1 for c in selected if c.split == s) for s in picked_fams
        },
        "min_family_size": min(fam_sizes.values()),
        "clip_ids": [c.clip_id for c in selected],
    }
    (out_dir / "subset_clip_ids.json").write_text(json.dumps(manifest, indent=2))

    print(f"[select_subset] {len(selected)} clips, {len(fam_sizes)} families "
          f"(per-split families {per_split_counts}, "
          f"per-split clips {manifest['clips_per_split']}, "
          f"min family size {manifest['min_family_size']})", flush=True)
    print(f"[select_subset] wrote {csv_path}", flush=True)
    print(f"[select_subset] wrote {out_dir / 'subset_clip_ids.json'}", flush=True)


if __name__ == "__main__":
    main()
