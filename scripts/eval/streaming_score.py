#!/usr/bin/env python
"""Streaming VBVR-Bench scorer — score videos AS THEY LAND (overlap with generation).

The stock VBVR-EvalKit ``run_evaluation.py`` scores a whole directory in one pass at
the end (~3 s/video → ~25-50 min for 500). This wrapper reuses its *per-video*
functions (``evaluate_single_video`` etc.) but polls the output dir, scores each new
mp4 exactly once (cached by path), and finalizes the moment ``--target`` videos are
scored — so the final Overall is ready seconds after generation finishes, on a CPU
helper pod (no GPU, no a100 quota). Per-video scoring is byte-identical to the stock
scorer (same functions, same ``--device`` default), so results stay comparable to the
baselines.

Usage:
  python streaming_score.py --model_path /outputs/eval/<run> --gt_base /outputs/vbvr-bench \
      [--target 500] [--device cuda] [--poll 30] [--idle-timeout 3600]
"""

import argparse
import json
import os
import sys
import time

# VBVR-EvalKit is cloned to /workspace/VBVR-EvalKit by the job.
sys.path.insert(0, os.environ.get("EVALKIT_DIR", "/workspace/VBVR-EvalKit"))
from run_evaluation import (  # noqa: E402
    NumpyEncoder,
    aggregate_score,
    collect_videos,
    evaluate_single_video,
    finalize_summary,
    find_gt_info,
    init_results,
    print_results,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True, help="Generated-video dir (/outputs/eval/<run>).")
    p.add_argument("--gt_base", required=True, help="VBVR-Bench GT root.")
    p.add_argument("--target", type=int, default=500, help="Expected total videos.")
    p.add_argument("--device", default="cuda", help="Match the stock scorer default (cuda).")
    p.add_argument("--poll", type=int, default=30, help="Seconds between polls for new videos.")
    p.add_argument(
        "--idle-timeout",
        type=int,
        default=3600,
        help="Finalize early if no new video appears for this many seconds (gen stalled/short).",
    )
    args = p.parse_args()

    name = os.path.basename(args.model_path.rstrip("/"))
    results = init_results(name, args.model_path)
    scored: set[str] = set()
    last_progress = time.time()

    print(
        f"[stream-score] {name}: streaming from {args.model_path} "
        f"(target={args.target}, device={args.device})",
        flush=True,
    )
    while len(scored) < args.target:
        new = [v for v in collect_videos(args.model_path) if v["video_path"] not in scored]
        for v in new:
            gt = find_gt_info(v["task_name"], v["video_idx"], args.gt_base)
            r = evaluate_single_video(v["video_path"], v["task_name"], gt, args.device)
            sample = {
                "video_path": v["video_path"],
                "video_file": v["video_file"],
                "task_name": v["task_name"],
                "split": v["split"],
                "category": v["category"],
                "folder": v["folder"],
                "score": float(r.get("score", 0.0)),
                "dimensions": r.get("dimensions", {}),
                "error": r.get("error", None),
            }
            results["samples"].append(sample)
            aggregate_score(results, sample)
            scored.add(v["video_path"])
        if new:
            last_progress = time.time()
            print(
                f"[stream-score] {name}: {len(scored)}/{args.target} scored (+{len(new)})",
                flush=True,
            )
        elif time.time() - last_progress > args.idle_timeout:
            print(
                f"[stream-score] {name}: no new videos for {args.idle_timeout}s at "
                f"{len(scored)}/{args.target} — finalizing early.",
                flush=True,
            )
            break
        if len(scored) < args.target:
            time.sleep(args.poll)

    finalize_summary(results)
    out_json = f"{args.model_path.rstrip('/')}_stream_results.json"
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2, cls=NumpyEncoder)
    print_results(results)
    # grep-friendly summary (matches the score watcher's parser)
    s = results["summary"]
    print(f"Overall:       {s['overall']['mean_score']:.4f}")
    print(f"In-Domain:     {s['In_Domain']['mean_score']:.4f}")
    print(f"Out-of-Domain: {s['Out_of_Domain']['mean_score']:.4f}")
    print(f"[stream-score] {name}: DONE {len(scored)}/{args.target} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
