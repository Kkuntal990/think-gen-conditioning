"""Raw VLM-cache forensics: are the cached features informative AT ALL?

Answers, on the real .pt caches (no model needed):
  1. Anisotropy: between-clip cosine of pooled features per layer/region — raw
     AND mean-centered (LLM hidden states live in a narrow cone; raw cosine ~1
     can be an artifact, centered cosine reveals actual signal).
  2. Massive activations: per-layer top-dim dominance (top-k mean|x| / median),
     and whether the top dims are constant across clips (a shared offset that
     any Linear/RMSNorm will amplify into apparent collapse).
  3. Discriminability: leave-one-out kNN accuracy predicting the task/generator
     label from pooled features (centered, cosine metric) — per layer, per region.
     If this is >> chance, the VLM IS sending valid, clip-specific tokens.
  4. Effective rank (participation ratio) of the across-clip feature cloud.

Usage (helper pod):
  python vlm_cache_stats.py --cache-root /outputs/vbvr-bench/vlm_cache \
      --limit 120 --device cuda --out /outputs/analysis/cache_stats_bench.json
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
from collections import Counter, defaultdict

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REGIONS = {"all": None, "image": 1, "instruction": 2, "think": 3}


def label_for(path: str, cache_root: str) -> str:
    """Task/generator label = first meaningful directory component under root."""
    rel = os.path.relpath(path, cache_root)
    parts = rel.split(os.sep)
    # bench: <split>/<task>/<idx>/ground_truth.pt -> task; train: <gen>/<task>/... -> gen
    for part in parts:
        if re.match(r"^(G-\d+|.+_data-generator)", part):
            return part
    return parts[1] if len(parts) > 2 else parts[0]


def pooled_features(rec: dict, region_code: int | None) -> torch.Tensor | None:
    """Mean-pool hidden [L,T,D] over tokens of one region -> [L,D] fp32."""
    hidden = rec["hidden"].float()  # [L,T,D]
    region = rec["token_region"]
    if region_code is None:
        mask = torch.ones_like(region, dtype=torch.bool)
    else:
        mask = region == region_code
    if int(mask.sum()) == 0:
        return None
    return hidden[:, mask, :].mean(dim=1)  # [L,D]


def pairwise_cos_mean(x: torch.Tensor) -> float:
    """Mean off-diagonal cosine over rows of x [N,D]."""
    xn = torch.nn.functional.normalize(x, dim=-1)
    c = xn @ xn.T
    n = c.shape[0]
    return float((c.sum() - c.diag().sum()) / (n * (n - 1)))


def participation_ratio(x: torch.Tensor) -> float:
    """PR of the across-row covariance spectrum of x [N,D] (rows centered)."""
    xc = x - x.mean(dim=0, keepdim=True)
    # SVD on [N,D] with N small: eigvals of Gram matrix
    g = xc @ xc.T
    ev = torch.linalg.eigvalsh(g).clamp_min(0)
    s, s2 = float(ev.sum()), float((ev**2).sum())
    return s * s / s2 if s2 > 0 else 0.0


def knn_accuracy(x: torch.Tensor, labels: list[str], k: int = 5) -> float:
    """Leave-one-out kNN (cosine) accuracy on rows of x [N,D]."""
    xn = torch.nn.functional.normalize(x - x.mean(dim=0, keepdim=True), dim=-1)
    sim = xn @ xn.T
    sim.fill_diagonal_(-2.0)
    correct = 0
    for i in range(len(labels)):
        _, idx = sim[i].topk(k)
        votes = Counter(labels[j] for j in idx.tolist())
        if votes.most_common(1)[0][0] == labels[i]:
            correct += 1
    return correct / len(labels)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--limit", type=int, default=120)
    p.add_argument(
        "--per-label",
        type=int,
        default=0,
        help=">0: pick exactly this many clips per label (labels with fewer "
        "are skipped) so leave-one-out kNN is interpretable.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="")
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.cache_root, "**", "*.pt"), recursive=True))
    if not paths:
        raise SystemExit(f"no .pt caches under {args.cache_root}")
    by_label: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        by_label[label_for(path, args.cache_root)].append(path)
    picked: list[str] = []
    if args.per_label > 0:
        # Fixed samples/label: every picked label is fully matchable in LOO-kNN.
        for lbl in sorted(by_label):
            if len(by_label[lbl]) >= args.per_label and len(picked) < args.limit:
                picked.extend(by_label[lbl][: args.per_label])
    else:
        # Stratify: round-robin across labels so every task family is covered.
        while len(picked) < args.limit and any(by_label.values()):
            for lbl in sorted(by_label):
                if by_label[lbl] and len(picked) < args.limit:
                    picked.append(by_label[lbl].pop(0))
    logger.info("caches=%d picked=%d labels=%d", len(paths), len(picked), len(by_label))

    feats: dict[str, list[torch.Tensor]] = {r: [] for r in REGIONS}
    labels: dict[str, list[str]] = {r: [] for r in REGIONS}
    tokstats: list[dict] = []
    n_layers = None
    for i, path in enumerate(picked):
        rec = torch.load(path, map_location="cpu", weights_only=False)
        lbl = label_for(path, args.cache_root)
        for rname, rcode in REGIONS.items():
            f = pooled_features(rec, rcode)
            if f is not None:
                feats[rname].append(f.to(args.device))
                labels[rname].append(lbl)
        n_layers = rec["hidden"].shape[0]
        # token-level norm + outlier-dim stats on a subsample of tokens
        h = rec["hidden"].float()
        step = max(1, h.shape[1] // 64)
        hs = h[:, ::step, :]
        tokstats.append(
            {
                "rms_per_layer": hs.pow(2).mean(dim=(1, 2)).sqrt().tolist(),
                "absmax_per_layer": hs.abs().amax(dim=(1, 2)).tolist(),
            }
        )
        if (i + 1) % 20 == 0:
            logger.info("loaded %d/%d", i + 1, len(picked))

    report: dict = {"n_clips": len(picked), "n_layers": n_layers, "regions": {}}
    for rname in REGIONS:
        if len(feats[rname]) < 10:
            continue
        x = torch.stack(feats[rname])  # [N,L,D]
        lbls = labels[rname]
        per_layer = []
        for layer in range(x.shape[1]):
            xl = x[:, layer, :]
            centered = xl - xl.mean(dim=0, keepdim=True)
            # top-dim dominance: mean |x| per dim over clips
            dim_mag = xl.abs().mean(dim=0)
            top5 = dim_mag.topk(5).values
            med = dim_mag.median()
            # do top dims vary across clips? std/mean on the top dim
            top_idx = int(dim_mag.argmax())
            top_col = xl[:, top_idx]
            per_layer.append(
                {
                    "cos_raw": round(pairwise_cos_mean(xl), 4),
                    "cos_centered": round(pairwise_cos_mean(centered), 4),
                    "pr_centered": round(participation_ratio(xl), 1),
                    "knn_acc": round(knn_accuracy(xl, lbls), 3),
                    "top5_over_median": [round(float(v / med), 1) for v in top5],
                    "top_dim_cv": round(float(top_col.std() / (top_col.abs().mean() + 1e-9)), 4),
                }
            )
        report["regions"][rname] = per_layer
        chance = 1.0 / len(set(lbls))
        best = max(pl["knn_acc"] for pl in per_layer)
        logger.info(
            "[%s] N=%d labels=%d chance=%.3f | best-layer kNN=%.3f | "
            "cos raw %.3f..%.3f centered %.3f..%.3f",
            rname,
            len(lbls),
            len(set(lbls)),
            chance,
            best,
            min(pl["cos_raw"] for pl in per_layer),
            max(pl["cos_raw"] for pl in per_layer),
            min(pl["cos_centered"] for pl in per_layer),
            max(pl["cos_centered"] for pl in per_layer),
        )

    rms = torch.tensor([t["rms_per_layer"] for t in tokstats]).mean(dim=0)
    amax = torch.tensor([t["absmax_per_layer"] for t in tokstats]).mean(dim=0)
    report["token_rms_per_layer"] = [round(float(v), 2) for v in rms]
    report["token_absmax_per_layer"] = [round(float(v), 1) for v in amax]
    logger.info("token RMS per layer: %s", report["token_rms_per_layer"])
    logger.info("token |max| per layer: %s", report["token_absmax_per_layer"])

    print("\n===== RAW CACHE FORENSICS REPORT =====")
    print(json.dumps(report, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
