"""Does the connector's existing RMSNorm fix the constant-direction problem? No — prove it.

The connector DOES normalize (``in_norm = RMSNorm(3072)``, connector.py:162) but
(a) AFTER the 4096→3072 projection and (b) RMSNorm is per-token scale correction,
not dataset-level de-biasing. This probe measures what the resampler actually
sees (the context tokens) under four preprocessing variants, on real caches:

  A  current   : proj(h)            -> RMSNorm(3072)   [the shipped pipeline]
  B  rms_first : RMSNorm(4096) on h -> proj            [SANA position, scale fix]
  C  centered  : (h - dataset per-dim mean) -> proj    [kills the constant]
  D  center+rms: RMSNorm(4096)(h - mean) -> proj       [both]

Metrics per variant (pooled per clip, per tap layer, then averaged):
  * between-clip cosine of the pooled context (constant-direction survives?)
  * leave-one-out 1-NN task accuracy (does task signal reach the resampler?)

Usage:
  PYTHONPATH=.../src python norm_position_probe.py \
      --cache-root /outputs/vbvr-bench/vlm_cache/qwen3vl8b-planning \
      --tasks 8 --per-task 3
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
from collections import defaultdict

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def rmsnorm(x: torch.Tensor) -> torch.Tensor:
    """RMSNorm with gamma=1 (init state) over the last dim."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def pairwise_cos_mean(x: torch.Tensor) -> float:
    xn = torch.nn.functional.normalize(x, dim=-1)
    c = xn @ xn.T
    n = c.shape[0]
    return float((c.sum() - c.diag().sum()) / (n * (n - 1)))


def knn1(x: torch.Tensor, labels: list[str]) -> float:
    xn = torch.nn.functional.normalize(x, dim=-1)
    sim = xn @ xn.T
    sim.fill_diagonal_(-2.0)
    hit = sum(1 for i in range(len(labels)) if labels[int(sim[i].argmax())] == labels[i])
    return hit / len(labels)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--tasks", type=int, default=8)
    p.add_argument("--per-task", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="")
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.cache_root, "**", "*.pt"), recursive=True))
    by_task: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        task = next(part for part in path.split(os.sep) if "data-generator" in part)
        by_task[task].append(path)
    tasks = [t for t in sorted(by_task) if len(by_task[t]) >= args.per_task][: args.tasks]
    picked = [(t, pp) for t in tasks for pp in by_task[t][: args.per_task]]
    logger.info("picked %d clips over %d tasks (chance=%.3f)",
                len(picked), len(tasks), 1 / len(tasks))

    hiddens, labels = [], []
    for t, path in picked:
        rec = torch.load(path, map_location="cpu", weights_only=False)
        hiddens.append(rec["hidden"].to(args.device, torch.float32))  # [L,T,4096]
        labels.append(t)
    n_tap, _, d_vlm = hiddens[0].shape

    torch.manual_seed(0)
    proj = torch.empty(n_tap, d_vlm, 3072, device=args.device)
    torch.nn.init.normal_(proj, std=d_vlm**-0.5)

    # dataset per-dim mean per layer: mean over clips of token-mean  [L,4096]
    mean = torch.stack([h.mean(dim=1) for h in hiddens]).mean(dim=0)

    def context(h: torch.Tensor, variant: str) -> torch.Tensor:
        """One clip's pooled context per layer [L,3072] as the resampler sees it."""
        if variant == "A_current":
            x = torch.einsum("ltv,lvd->ltd", h, proj)
            x = rmsnorm(x)                       # RMSNorm(3072) AFTER projection
        elif variant == "B_rms_first":
            x = torch.einsum("ltv,lvd->ltd", rmsnorm(h), proj)
        elif variant == "C_centered":
            x = torch.einsum("ltv,lvd->ltd", h - mean[:, None, :], proj)
        elif variant == "D_center_rms":
            x = torch.einsum("ltv,lvd->ltd", rmsnorm(h - mean[:, None, :]), proj)
        else:
            raise ValueError(variant)
        return x.mean(dim=1)                     # pool tokens -> [L,3072]

    report: dict = {"n_clips": len(picked), "n_tasks": len(tasks),
                    "chance": round(1 / len(tasks), 3)}
    for variant in ("A_current", "B_rms_first", "C_centered", "D_center_rms"):
        feats = torch.stack([context(h, variant) for h in hiddens])  # [N,L,3072]
        cos_layers = [pairwise_cos_mean(feats[:, layer]) for layer in range(n_tap)]
        knn_layers = [knn1(feats[:, layer], labels) for layer in range(n_tap)]
        report[variant] = {
            "between_clip_cos_mean": round(sum(cos_layers) / n_tap, 4),
            "between_clip_cos_max": round(max(cos_layers), 4),
            "knn1_best_layer": round(max(knn_layers), 3),
            "knn1_mean": round(sum(knn_layers) / n_tap, 3),
        }
        logger.info("[%s] %s", variant, report[variant])

    print("\n===== NORM POSITION PROBE =====")
    print(json.dumps(report, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
