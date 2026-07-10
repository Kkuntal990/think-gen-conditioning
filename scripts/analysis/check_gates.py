"""Go/no-go gate check before any long A100 run (owner-mandated).

Reads a run's ``conditioning_metrics.jsonl`` (written by
``think_gen.instrumentation.ConditioningMonitor``) and evaluates the six hard
gates over the tail window. Exit code 0 = all applicable gates PASS, 1 = any
FAIL, 2 = metrics missing. Wire this into the probe workflow: a full 4xA100
launch requires a green exit from the 5k-step probe's metrics.

Usage:
  python check_gates.py /outputs/checkpoints/<run>/conditioning_metrics.jsonl
  python check_gates.py <path> --window 20 --json
"""

from __future__ import annotations

import argparse
import json
import sys

from think_gen.instrumentation import evaluate_gates


def _dose_lines(records: list[dict]) -> list[str]:
    """Compact per-block × per-timestep dose readout from the latest detailed record.

    Informational (NOT a gate): localises WHERE (block) and WHEN (diffusion t) the
    dose runs hot, so a high ``dose_ratio_mean`` can be traced to a block/noise band
    instead of guessed at. Empty if the run predates dose_detail capture.
    """
    rec = next((r for r in reversed(records) if "dose_detail" in r), None)
    if not rec:
        return []
    lines = [
        f"dose distribution @ step {rec.get('step')}  "
        f"p95_max={rec.get('dose_p95_max')}  t_range={rec.get('dose_t_range')}"
    ]
    detail = rec["dose_detail"]
    hot = sorted(detail.items(), key=lambda kv: kv[1].get("dose_p95", 0.0), reverse=True)
    for blk, d in hot[:6]:
        worst = max(d.get("tbins", []), key=lambda b: b["p95"], default=None)
        tb = f"  worst t∈[{worst['t_lo']},{worst['t_hi']}] p95={worst['p95']}" if worst else ""
        lines.append(
            f"  block {blk:>3}  p50={d.get('dose_p50')} p95={d.get('dose_p95')} "
            f"tok_p95_max={d.get('tok_p95_max')}{tb}"
        )
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics_path", help="conditioning_metrics.jsonl of the run")
    p.add_argument("--window", type=int, default=20, help="tail records to judge on")
    p.add_argument(
        "--profile",
        default="triage",
        choices=["kill", "triage"],
        help="kill = pre-5k E0 plumbing check (reject broken only); "
        "triage = 5k winner rule (live/stable/non-collapsed/utilized).",
    )
    p.add_argument("--json", action="store_true", help="machine-readable output")
    args = p.parse_args()

    records = []
    try:
        with open(args.metrics_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    except FileNotFoundError:
        print(f"NO METRICS: {args.metrics_path} not found", file=sys.stderr)
        raise SystemExit(2)
    if not records:
        print(f"NO METRICS: {args.metrics_path} is empty", file=sys.stderr)
        raise SystemExit(2)

    gates = evaluate_gates(records, window=args.window, profile=args.profile)
    if args.json:
        rec = next((r for r in reversed(records) if "dose_detail" in r), None)
        print(
            json.dumps(
                {
                    "profile": args.profile,
                    "last_step": records[-1].get("step"),
                    "gates": gates,
                    "dose_detail": rec.get("dose_detail") if rec else None,
                    "dose_p95_max": rec.get("dose_p95_max") if rec else None,
                },
                indent=1,
            )
        )
    else:
        print(
            f"profile: {args.profile}  last step: {records[-1].get('step')}  "
            f"(judging last {args.window} records)"
        )
        width = max(len(k) for k in gates)
        for name, g in gates.items():
            status = {True: "PASS", False: "FAIL", None: "n/a "}[g["passed"]]
            print(f"  [{status}] {name:<{width}}  value={g['value']}  need: {g['requirement']}")
        for line in _dose_lines(records):
            print("  " + line)

    failed = [k for k, g in gates.items() if g["passed"] is False]
    if failed:
        print(f"\nNO-GO: {len(failed)} gate(s) failed: {', '.join(failed)}", file=sys.stderr)
        raise SystemExit(1)
    print("\nGO: all applicable gates pass")


if __name__ == "__main__":
    main()
