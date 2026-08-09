#!/usr/bin/env python
"""Stamp the OBSERVED_MOTION arm's artifacts as a NON-DEPLOYABLE ceiling diagnostic.

THROWAWAY research infra. ``run_all.py`` / ``lever_a_sweep.py`` are approach-agnostic:
they emit verdict strings like "FiLM/adaLN conditioning is justified" / "use
cross-attention" with NO awareness that a given arm's cache peeked at the future. The
OBSERVED_MOTION arm feeds the VLM uniformly-sampled frames spanning the GT video
(``np.linspace(0, n-1, N)`` INCLUDES the last frame), so its reasoning cache literally
contains final-frame content and will almost certainly clear the incremental bar — but
a positive there does NOT justify building deployable conditioning, because at
generation time the future frames do not exist.

This runs ONLY for the ceiling arm (guarded in the Job by prompt-variant/num-frames)
and:
  * prepends a NON-DEPLOYABLE banner to report.md + lever_a_report.md (the files a
    human opens), so the verdict strings are read as a CEILING, not a recommendation,
  * writes a standalone CEILING_NON_DEPLOYABLE.md,
  * sets ``ceiling=true`` / ``deployable=false`` (+ a note) in results.json and
    lever_a_results.json (the machine-readable artifacts).

    python flag_ceiling.py --out-dir /outputs/analysis/decodability_probe_v2/observed_motion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BANNER = (
    "> ⚠️ **CEILING DIAGNOSTIC — NOT DEPLOYABLE.**\n"
    ">\n"
    "> This arm feeds the VLM uniformly-sampled frames spanning the GT video, so it\n"
    "> **sees the FUTURE** (the sampled frames include the final frame). A positive\n"
    "> incremental result here does **NOT** justify building conditioning — at\n"
    "> generation time those future frames do not exist. It answers only whether\n"
    "> **any** decodable final-frame signal exists when the VLM observes the motion.\n"
    "> The verdict strings below (e.g. 'FiLM/adaLN justified', 'use cross-attention')\n"
    "> are approach-agnostic and must be read as a CEILING, never a build recommendation.\n"
)

CEILING_NOTE = (
    "observed_motion sees the FUTURE video (sampled frames include the final frame); "
    "a positive does NOT justify deployable conditioning — it is a ceiling only."
)


def _prepend(path: Path) -> None:
    if path.is_file():
        path.write_text(BANNER + "\n" + path.read_text())
        print(f"[ceiling] prepended banner -> {path}", flush=True)


def _flag_json(path: Path) -> None:
    if path.is_file():
        d = json.loads(path.read_text())
        d["ceiling"] = True
        d["deployable"] = False
        d["ceiling_note"] = CEILING_NOTE
        path.write_text(json.dumps(d, indent=2, default=float))
        print(f"[ceiling] flagged {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="stamp the ceiling arm's artifacts NON-DEPLOYABLE")
    ap.add_argument("--out-dir", required=True, help="the observed_motion approach out-dir")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "CEILING_NON_DEPLOYABLE.md").write_text(BANNER)
    for md in ("report.md", "lever_a_report.md"):
        _prepend(out_dir / md)
    for js in ("results.json", "lever_a_results.json"):
        _flag_json(out_dir / js)
    print(f"[ceiling] done stamping {out_dir}", flush=True)


if __name__ == "__main__":
    main()
