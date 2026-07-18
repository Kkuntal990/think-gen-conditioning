"""Semantic-geometry (hash-risk) check of a trained connector via task-kNN.

Question: after training with align + ANGULAR-dispersive anchor losses, is the
connector's pooled output still SEMANTICALLY organized (similar tasks near each
other), or has the dispersive repulsion degraded it toward an arbitrary
well-separated clip-ID code?

Known anchor: pooled centered raw-VLM features are ~90-100% task-kNN accurate
(docs/vlm-conditioning-rca.md), so the raw-VLM column doubles as a harness
self-check. Three representations per clip, all pooled to one vector:

  * ``target``: pooled centered raw VLM feature (``connector.pooled_input_target``,
    the align-loss target) — the semantic upper anchor.
  * ``init``:   pooled connector output at RANDOM INIT (fixed seed) — the floor a
    trained connector must beat to claim training helped.
  * ``a1``:     pooled connector output under the trained checkpoint.

Metrics per representation (each under raw / l2-normalized / sample-mean-centered
cosine variants — l2 is numerically identical to raw under cosine and is included
as an auditability check): leave-one-out kNN task accuracy (k=1/5/10, cosine),
mean within-task vs between-task cosine gap, and mean silhouette (cosine).

Task labels are derived from the ``video`` path structure (VBVR is organized like
``<split>/<task>/<idx>/...``): the script audits distinct-value counts per path
level over the whole metadata and picks (or takes via ``--label-level``) the level
that identifies the task type, printing the distribution so the choice is auditable.

Run on the CPU forensics pod (k8s/pod-forensics.yaml — never a GPU):

  PYTHONPATH=/outputs/think-gen-knn-src/src python connector_knn.py \\
      --metadata /outputs/vbvr/Wan2.2-TI2V-5B/metadata_vlm_full.csv \\
      --vlm-base /outputs/vbvr \\
      --ckpt /outputs/checkpoints/<run>/step-3000.safetensors \\
      --out /outputs/analysis/connector_knn_a1.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import PurePosixPath

import torch

from think_gen.connector import VLMWanConnector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONNECTOR_PREFIX = "pipe.vlm_conditioner.connector."


# --------------------------------------------------------------------------
# Label derivation from the video path structure
# --------------------------------------------------------------------------
def audit_path_levels(videos: list[str], max_levels: int = 6) -> list[dict]:
    """Distinct-value counts per directory level (filename excluded), for auditing."""
    audit = []
    for level in range(max_levels):
        values = []
        for v in videos:
            parts = PurePosixPath(v).parts
            if level < len(parts) - 1:  # last part is the filename
                values.append(parts[level])
        if not values:
            break
        counts = Counter(values)
        audit.append(
            {
                "level": level,
                "n_rows_with_level": len(values),
                "n_distinct": len(counts),
                "examples": [v for v, _ in counts.most_common(5)],
            }
        )
    return audit


def pick_label_level(audit: list[dict], n_rows: int) -> int:
    """Shallowest level whose cardinality looks like a task type, not split/clip-ID.

    Rule: 6 <= n_distinct <= min(200, n_rows/20) and the level exists for every
    row. VBVR is ``<split>/<task>/<idx>/...`` → split has ~1-3 values, task ~20-30,
    idx ~10k+; this picks the task level.
    """
    for entry in audit:
        if entry["n_rows_with_level"] < n_rows:
            continue
        if 6 <= entry["n_distinct"] <= min(200, max(6, n_rows // 20)):
            return int(entry["level"])
    raise SystemExit(
        "no path level looks like a task label; pass --label-level explicitly. "
        f"Audit: {json.dumps(audit, indent=1)}"
    )


def label_for(video: str, level: int) -> str | None:
    parts = PurePosixPath(video).parts
    if level >= len(parts) - 1:
        return None
    return parts[level]


# --------------------------------------------------------------------------
# Stratified, truncation-safe sampling plan
# --------------------------------------------------------------------------
def build_plan(
    rows: list[dict], level: int, target_total: int, min_tasks: int, max_tasks: int, seed: int
) -> tuple[list[dict], dict]:
    """Round-robin interleaved stratified sample: truncating the plan at ANY
    prefix keeps it (near-)balanced across tasks, so the time-budget cut below
    cannot skew the label distribution.

    When there are more than ``max_tasks`` labels, a seeded random subset is
    used: with e.g. 100 tasks and a 240-clip budget, only ~2 same-task LOO
    neighbors would exist per clip and k=5/10 kNN would be degenerate. 24 tasks
    x ~10 clips mirrors the RCA protocol (24 tasks x 5, kNN 90-100%).
    """
    by_label: dict[str, list[dict]] = {}
    unlabeled = 0
    for row in rows:
        lab = label_for(row["video"], level)
        if lab is None:
            unlabeled += 1
            continue
        by_label.setdefault(lab, []).append(row)
    if len(by_label) < min_tasks:
        raise SystemExit(f"only {len(by_label)} distinct labels at level {level} (< {min_tasks})")
    rng = random.Random(seed)
    n_labels_total = len(by_label)
    labels = sorted(by_label)
    if 0 < max_tasks < len(labels):
        labels = sorted(rng.sample(labels, max_tasks))
    for lab in labels:
        rng.shuffle(by_label[lab])
    cap = max(2, -(-target_total // len(labels)))  # ceil division
    columns = [by_label[lab][:cap] for lab in labels]
    plan: list[dict] = []
    for i in range(cap):  # round-robin: one clip per task per pass
        for col in columns:
            if i < len(col):
                plan.append(col[i])
    plan = plan[:target_total]
    info = {
        "label_level": level,
        "n_labels_total": n_labels_total,
        "n_labels_used": len(labels),
        "per_task_cap": cap,
        "unlabeled_rows_skipped": unlabeled,
        "used_label_distribution": {lab: len(by_label[lab]) for lab in labels},
        "planned_total": len(plan),
    }
    return plan, info


# --------------------------------------------------------------------------
# Metrics (torch-only; sklearn not assumed on the pod)
# --------------------------------------------------------------------------
def _knn_loo_accuracy(sim: torch.Tensor, y: torch.Tensor, k: int) -> float:
    """Leave-one-out kNN accuracy from a [n,n] cosine-similarity matrix.

    Majority vote over the k nearest; ties broken by summed similarity per class.
    """
    n = sim.shape[0]
    s = sim.clone()
    s.fill_diagonal_(-torch.inf)
    idx = s.topk(min(k, n - 1), dim=1).indices  # [n,k]
    correct = 0
    n_classes = int(y.max()) + 1
    for i in range(n):
        votes = torch.zeros(n_classes)
        simsum = torch.zeros(n_classes)
        for j in idx[i]:
            votes[y[j]] += 1
            simsum[y[j]] += float(s[i, j])
        best = torch.nonzero(votes == votes.max()).flatten()
        pred = best[simsum[best].argmax()] if len(best) > 1 else best[0]
        correct += int(pred == y[i])
    return correct / n


def geometry_metrics(x: torch.Tensor, y: torch.Tensor) -> dict:
    """kNN / cosine-gap / silhouette for one representation matrix ``x`` [n,d]."""
    xn = torch.nn.functional.normalize(x.float(), dim=-1)
    sim = xn @ xn.T  # [n,n] cosine
    same = y[:, None] == y[None, :]
    off_diag = ~torch.eye(len(y), dtype=torch.bool)
    within = sim[same & off_diag]
    between = sim[~same]
    dist = 1.0 - sim  # cosine distance

    # silhouette (cosine): a = mean dist to own class (excl self), b = min other-class mean
    n_classes = int(y.max()) + 1
    sils = []
    for i in range(len(y)):
        own = same[i] & off_diag[i]
        if own.sum() == 0:
            continue
        a = float(dist[i][own].mean())
        b = min(
            float(dist[i][y == c].mean())
            for c in range(n_classes)
            if c != int(y[i]) and (y == c).any()
        )
        sils.append((b - a) / max(a, b, 1e-12))
    return {
        "knn_acc": {f"k={k}": round(_knn_loo_accuracy(sim, y, k), 4) for k in (1, 5, 10)},
        "within_task_cos": round(float(within.mean()), 4),
        "between_task_cos": round(float(between.mean()), 4),
        "cos_gap": round(float(within.mean() - between.mean()), 4),
        "silhouette_cos": round(sum(sils) / max(len(sils), 1), 4),
    }


def all_variants(x: torch.Tensor, y: torch.Tensor) -> dict:
    """raw / l2-normalized / sample-mean-centered variants of the cosine metrics.

    l2norm_cos is identical to raw_cos by construction (cosine is per-vector
    scale-invariant); it is computed independently as an auditability check.
    centered_cos removes the shared across-sample mean first — the variant most
    sensitive to 'one constant vector + tiny clip-specific residual' collapse.
    """
    return {
        "raw_cos": geometry_metrics(x, y),
        "l2norm_cos": geometry_metrics(torch.nn.functional.normalize(x.float(), dim=-1), y),
        "centered_cos": geometry_metrics(x.float() - x.float().mean(dim=0, keepdim=True), y),
    }


# --------------------------------------------------------------------------
# Connector construction
# --------------------------------------------------------------------------
def connector_from_ckpt_shapes(conn_sd: dict, num_heads: int, seed: int) -> VLMWanConnector:
    """Build a connector whose architecture matches the checkpoint's shapes."""
    n_tap, d_vlm, d_dit = conn_sd["proj_w"].shape
    num_latents = conn_sd["latents"].shape[0]
    depth = 1 + max(int(k.split(".")[1]) for k in conn_sd if k.startswith("blocks."))
    torch.manual_seed(seed)
    return VLMWanConnector(
        d_vlm=d_vlm,
        n_tap_layers=n_tap,
        d_dit=d_dit,
        num_latents=num_latents,
        depth=depth,
        num_heads=num_heads,
    )


@torch.no_grad()
def pooled_outputs(conn: VLMWanConnector, rec: dict) -> torch.Tensor:
    h = rec["hidden"].to(torch.float32).unsqueeze(0)
    r = rec["token_region"].unsqueeze(0)
    s = rec.get("stage_mask")
    s = s.unsqueeze(0) if s is not None else None
    return conn(h, r, s)[0].mean(dim=0)  # [N,d] -> pooled [d]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", default="/outputs/vbvr/Wan2.2-TI2V-5B/metadata_vlm_full.csv")
    p.add_argument("--vlm-base", default="/outputs/vbvr", help="Base for vlm_feature rel paths.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label-level", type=int, default=-1, help="-1 = auto-pick (audited).")
    p.add_argument("--min-tasks", type=int, default=8)
    p.add_argument(
        "--max-tasks",
        type=int,
        default=24,
        help="Seeded random subset of labels when there are more (0 = use all).",
    )
    p.add_argument("--target-total", type=int, default=240)
    p.add_argument("--min-total", type=int, default=150, help="Floor when the time budget cuts.")
    p.add_argument("--time-budget-s", type=float, default=3300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-heads", type=int, default=8, help="Not recoverable from the ckpt.")
    p.add_argument("--out", default="")
    p.add_argument("--plan-only", action="store_true", help="Audit labels + plan, then exit.")
    args = p.parse_args()

    report: dict = {"config": vars(args).copy()}

    # ---- metadata + label scheme ----
    csv.field_size_limit(sys.maxsize)  # prompts can be long
    with open(args.metadata, newline="") as f:
        rows = [{"video": r["video"], "vlm_feature": r["vlm_feature"]} for r in csv.DictReader(f)]
    logger.info("metadata: %d rows from %s", len(rows), args.metadata)
    audit = audit_path_levels([r["video"] for r in rows])
    level = args.label_level if args.label_level >= 0 else pick_label_level(audit, len(rows))
    report["label_scheme"] = {"path_level_audit": audit, "chosen_level": level}
    logger.info("path-level audit: %s", json.dumps(audit))
    logger.info("chosen label level: %d", level)

    plan, plan_info = build_plan(
        rows, level, args.target_total, args.min_tasks, args.max_tasks, args.seed
    )
    report["sampling"] = plan_info
    logger.info("sampling plan: %s", json.dumps(plan_info))
    if args.plan_only:
        print(json.dumps(report, indent=1))
        return

    # ---- checkpoint + connectors ----
    from safetensors.torch import load_file

    sd = load_file(args.ckpt)
    conn_sd = {
        k[len(CONNECTOR_PREFIX) :]: v for k, v in sd.items() if k.startswith(CONNECTOR_PREFIX)
    }
    if "feature_mean" not in conn_sd:
        raise SystemExit(f"{args.ckpt} has no {CONNECTOR_PREFIX}feature_mean — wrong checkpoint?")

    conn_a1 = connector_from_ckpt_shapes(conn_sd, args.num_heads, args.seed)
    conn_a1.load_state_dict(conn_sd, strict=True)  # raises on any key/shape mismatch
    conn_a1 = conn_a1.eval()

    # feature_mean must come FROM THE CHECKPOINT and be non-zero (no refit fallback).
    fm_abs = float(conn_a1.get_buffer("feature_mean").abs().mean())
    assert fm_abs > 0, "checkpoint feature_mean is all-zero — refuse to run uncentred"
    report["feature_mean"] = {"source": "checkpoint", "abs_mean": round(fm_abs, 4)}
    logger.info("feature_mean from ckpt: abs mean %.4f (non-zero OK)", fm_abs)

    # Random-init twin (fixed seed), SAME ckpt feature_mean so both columns see the
    # same centering and differ only in trained weights.
    conn_init = connector_from_ckpt_shapes(conn_sd, args.num_heads, args.seed).eval()
    conn_init.get_buffer("feature_mean").copy_(conn_a1.get_buffer("feature_mean"))
    logger.info(
        "connectors ready: d_vlm=%d n_tap=%d d_dit=%d N=%d depth=%d",
        conn_a1.d_vlm,
        conn_a1.n_tap_layers,
        conn_a1.d_dit,
        conn_a1.num_latents,
        len(conn_a1.blocks),
    )

    # ---- per-clip features (load each cache once; forward twice) ----
    targets, z_inits, z_a1s, labels, failures = [], [], [], [], 0
    t0 = time.time()
    budget_note = None
    i = 0
    while i < len(plan):
        row = plan[i]
        i += 1
        path = os.path.join(args.vlm_base, row["vlm_feature"])
        try:
            rec = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # cache existence was checked at metadata build; rare
            failures += 1
            logger.warning("skip %s: %s", path, e)
            continue
        with torch.no_grad():
            h = rec["hidden"].to(torch.float32).unsqueeze(0)
            targets.append(conn_a1.pooled_input_target(h)[0])
            z_inits.append(pooled_outputs(conn_init, rec))
            z_a1s.append(pooled_outputs(conn_a1, rec))
        labels.append(label_for(row["video"], level))
        del rec, h
        elapsed = time.time() - t0
        n_done = len(labels)
        if n_done % 20 == 0:
            logger.info("processed %d/%d clips (%.1f s/clip)", n_done, len(plan), elapsed / n_done)
        # time budget: project after a warm sample; truncate the ROUND-ROBIN plan
        # (stays balanced) but never below min_total.
        if n_done == 12 and budget_note is None:
            projected = elapsed / n_done * len(plan)
            if projected > args.time_budget_s:
                keep = max(args.min_total, int(args.time_budget_s / (elapsed / n_done)))
                if keep < len(plan):
                    budget_note = (
                        f"projected {projected:.0f}s > budget {args.time_budget_s:.0f}s; "
                        f"cut plan {len(plan)} -> {keep} clips (round-robin, stays balanced)"
                    )
                    logger.warning(budget_note)
                    plan = plan[:keep]
        if elapsed > args.time_budget_s * 1.2 and n_done >= args.min_total:
            budget_note = f"hard stop at {n_done} clips after {elapsed:.0f}s (budget overrun)"
            logger.warning(budget_note)
            break

    y_names = sorted(set(labels))
    y = torch.tensor([y_names.index(lab) for lab in labels])
    report["sample"] = {
        "n_clips": len(labels),
        "n_tasks": len(y_names),
        "per_task_counts": dict(sorted(Counter(labels).items())),
        "load_failures": failures,
        "seconds_total": round(time.time() - t0, 1),
        "time_budget_note": budget_note,
    }
    logger.info("sample: %s", json.dumps(report["sample"]))
    if len(y_names) < args.min_tasks:
        raise SystemExit(f"only {len(y_names)} tasks survived sampling (< {args.min_tasks})")

    # ---- metrics ----
    reps = {
        "target_raw_vlm_pooled": torch.stack(targets),
        "connector_random_init": torch.stack(z_inits),
        "connector_a1_trained": torch.stack(z_a1s),
    }
    report["results"] = {}
    for name, x in reps.items():
        report["results"][name] = all_variants(x, y)
        logger.info("[%s] %s", name, json.dumps(report["results"][name]))

    print("\n===== CONNECTOR SEMANTIC-GEOMETRY (kNN) REPORT =====")
    print(json.dumps(report, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
