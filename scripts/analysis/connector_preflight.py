#!/usr/bin/env python
"""Pre-flight forensic: is the connector's preprocessing sane on 32B caches?

The connector was designed and tuned against Qwen3-VL-**8B** features (d_vlm 4096, 8 taps of
36 layers). The 32B caches change three things at once — d_vlm 5120, 8 taps of 64 layers, and a
longer sequence whose columns are ~62% IMAGE at native resolution. ``feature_mean`` is
load-bearing (see docs/vlm-conditioning-rca.md: without it the projected context looks collapsed
at between-clip cos 0.96 even when task signal is intact), so it is worth measuring rather than
assuming before spending GPUs on a training run.

Reports, from real caches and with NO training:

* **Cache shape / region census** — T, and how it splits across IMAGE / INSTRUCTION / THINK.
  This is what decides whose statistics dominate an all-token centering mean.
* **Massive activations** — the per-layer max |mean| channel, which is what ``feature_mean``
  exists to remove.
* **Collapse metrics on the projected context**, the RCA's own gate set:
  ``between_clip_cos`` (clip-invariance; ~0.99 is the failure signature) and effective rank.
* The same metrics under **both** centering fits — ``attended`` (all columns, historical) and
  ``reasoning`` (reasoning columns only) — so the choice is made on evidence.

Deliberately runs on CPU with an untrained connector: the question is whether the *inputs and
preprocessing* are well-conditioned, which is a property of the data and the fixed ops, not of
learned weights.

Usage:
    python connector_preflight.py --cache-root /outputs/vbvr/vlm_cache/qwen3vl32b-endstate-100k \\
        --n-clips 24 --out /outputs/analysis/connector_preflight_32b.json
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--n-clips", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-latents", type=int, default=128)
    p.add_argument("--seed", type=int, default=20260808)
    return p.parse_args()


def collapse_metrics(tokens) -> dict[str, float]:
    """Clip-invariance and effective rank of a set of conditioning-token tensors.

    Args:
        tokens: ``[B, N, d]`` connector output (or any per-clip token block).

    Returns:
        ``between_clip_cos`` (mean pairwise cosine of clip-pooled vectors; ->1 means the
        conditioning carries no clip-specific information) and ``eff_rank`` (participation
        ratio of the pooled matrix's singular values).
    """
    import torch

    pooled = tokens.mean(dim=1).double()  # [B, d]
    pooled = pooled - pooled.mean(0, keepdim=True)
    normed = pooled / pooled.norm(dim=1, keepdim=True).clamp_min(1e-12)
    gram = normed @ normed.T
    b = gram.shape[0]
    off = (gram.sum() - gram.diag().sum()) / (b * (b - 1))
    sv = torch.linalg.svdvals(pooled)
    p = sv / sv.sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
    return {"between_clip_cos": float(off), "eff_rank": eff_rank}


def main() -> None:
    """Run the forensic and write a JSON report."""
    import torch

    from think_gen.conditioning import TokenRegion, reasoning_token_mask
    from think_gen.connector import VLMWanConnector

    args = parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # Resolve paths from the phase-1 manifest, NOT rglob. Walking the cache tree means
    # enumerating ~100k files on cephfs, which takes >10 min and dwarfs the actual work; the
    # _gen jsonls already list every video, so sample there and map to cache paths.
    from think_gen.conditioning import cache_path_for

    gen_dir = args.cache_root / "_gen"
    videos: list[str] = []
    for jf in sorted(gen_dir.glob("*.jsonl")):
        with jf.open() as fh:
            for line in fh:
                try:
                    videos.append(json.loads(line)["video"])
                except Exception:  # noqa: BLE001 - tolerate a torn line
                    continue
    if not videos:
        raise SystemExit(f"no phase-1 records under {gen_dir}")
    rng.shuffle(videos)
    paths, seen = [], 0
    for v in videos:  # take the first n_clips whose cache actually exists
        cp = cache_path_for(args.cache_root, v)
        seen += 1
        if cp.exists():
            paths.append(cp)
        if len(paths) >= args.n_clips:
            break
    if not paths:
        raise SystemExit(f"no .pt caches found for any of {seen} sampled videos")
    logger.info(
        "sampled %d caches (from %d manifest rows, %d probed)", len(paths), len(videos), seen
    )

    recs, census, per_layer_absmax = [], [], []
    for p in paths:
        rec = torch.load(p, map_location="cpu", weights_only=False)
        h = rec["hidden"].float()  # [L, T, d]
        reg = rec["token_region"]
        recs.append((h, reg, rec.get("stage_mask")))
        counts = {r.name: int((reg == int(r)).sum()) for r in TokenRegion}
        counts["T"] = int(reg.numel())
        census.append(counts)
        # per-layer channel means: the massive-activation signature feature_mean removes
        per_layer_absmax.append(h.mean(dim=1).abs().max(dim=-1).values.tolist())

    n_tap, _, d_vlm = recs[0][0].shape
    t_all = sum(c["T"] for c in census)
    frac = {r.name: sum(c[r.name] for c in census) / max(1, t_all) for r in TokenRegion}
    logger.info("n_tap=%d d_vlm=%d | mean T=%.0f", n_tap, d_vlm, t_all / len(census))
    logger.info("region fractions: %s", {k: round(v, 3) for k, v in frac.items()})

    # PER-TAP INFORMATIVENESS. The tap policy picks 8 layers by RELATIVE depth, so the 8B's
    # "layer 5 of 36" becomes "layer 9 of 64" on the 32B — equal fraction, but not the same
    # computational stage, and the policy was never validated at this depth. A tap whose
    # clip-pooled states are near-identical across clips contributes no clip-specific signal
    # no matter what the connector learns, so measure each tap separately over the REASONING
    # columns (the ones carrying the plan).
    import torch as _t

    tap_stats = []
    for layer in range(n_tap):
        pooled = _t.stack(
            [h[layer][reasoning_token_mask(reg)].mean(0).double() for h, reg, _ in recs]
        )
        pooled = pooled - pooled.mean(0, keepdim=True)
        normed = pooled / pooled.norm(dim=1, keepdim=True).clamp_min(1e-12)
        g = normed @ normed.T
        bb = g.shape[0]
        sv = _t.linalg.svdvals(pooled)
        pr = sv / sv.sum().clamp_min(1e-12)
        tap_stats.append(
            {
                "tap": layer,
                "between_clip_cos": float((g.sum() - g.diag().sum()) / (bb * (bb - 1))),
                "eff_rank": float(_t.exp(-(pr * _t.log(pr.clamp_min(1e-12))).sum())),
            }
        )
    logger.info(
        "per-tap between_clip_cos: %s",
        [round(s["between_clip_cos"], 3) for s in tap_stats],
    )

    report: dict = {
        "cache_root": str(args.cache_root),
        "per_tap_reasoning": tap_stats,
        "n_clips": len(recs),
        "n_tap": n_tap,
        "d_vlm": d_vlm,
        "mean_T": t_all / len(census),
        "region_fractions": frac,
        "per_layer_channel_absmax_mean": [
            sum(v[i] for v in per_layer_absmax) / len(per_layer_absmax) for i in range(n_tap)
        ],
        "modes": {},
    }

    for mode in ("none", "attended", "reasoning"):
        conn = VLMWanConnector(d_vlm=d_vlm, n_tap_layers=n_tap, num_latents=args.num_latents).eval()
        if mode != "none":
            # Fit exactly as training does: running per-layer per-dim token sum.
            def _stream():
                for h, reg, _ in recs:
                    yield h[:, reasoning_token_mask(reg), :] if mode == "reasoning" else h

            total, n_tokens, n_caches = conn.partial_feature_sum(_stream())
            conn.set_feature_mean_from_sum(total, n_tokens)
            logger.info(
                "%s: fitted feature_mean over %d tokens from %d caches (norm %.1f)",
                mode,
                n_tokens,
                n_caches,
                float(conn.feature_mean.norm()),
            )

        outs = []
        with torch.no_grad():
            for h, reg, sm in recs:
                out = conn(
                    h.unsqueeze(0),
                    reg.unsqueeze(0),
                    stage_mask=None if sm is None else sm.unsqueeze(0),
                )
                outs.append(out[0])
        m = collapse_metrics(torch.stack(outs))
        m["feature_mean_norm"] = float(conn.feature_mean.norm())
        report["modes"][mode] = m
        logger.info(
            "%-9s between_clip_cos=%.4f eff_rank=%.2f", mode, m["between_clip_cos"], m["eff_rank"]
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    logger.info("=== CONNECTOR_PREFLIGHT_DONE -> %s ===", args.out)


if __name__ == "__main__":
    main()
