"""Connector forensics: is the collapse ARCHITECTURAL (present at random init)
or a TRAINING artifact (gate blocked all learning)?

Compares a RANDOM-INIT connector vs the TRAINED one (from the run checkpoint)
on the same real caches:
  1. Between-clip cosine of output tokens (raw + centered) — random vs trained.
     If random-init already gives cosine ~1, the architecture mean-pools into a
     constant regardless of training (attention-dilution/anisotropy story).
  2. Content sensitivity: ||out(real) - out(shuffled-other-clip)|| vs
     ||out(real) - out(zeros)|| vs token norm — how much of the output is input?
  3. Input composition BEFORE in_norm: ||proj(hidden)|| vs ||layer_emb|| vs
     ||region_emb|| vs ||stage_emb|| — does content or additive bias dominate?
  4. Trained-ckpt param forensics: gates, ||k_vlm/v_vlm - init-scale||, whether
     proj_w/latents moved at all from what init statistics would predict.
  5. Within-clip token geometry after removing each clip's shared mean: residual
     energy, SVD effective/stable rank, and top-component energy. This separates
     "128 identical tokens" from "128 useful residuals hidden by one common vector".

Usage:
  PYTHONPATH=/outputs/think-gen-analysis-src/src python connector_forensics.py \
      --cache-root /outputs/vbvr-bench/vlm_cache --limit 24 \
      --ckpt /outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-lora/step-24976.safetensors
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os

import torch

from think_gen.connector import VLMWanConnector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONNECTOR_PREFIX = "pipe.vlm_conditioner.connector."


def pairwise_cos_mean(x: torch.Tensor) -> float:
    xn = torch.nn.functional.normalize(x, dim=-1)
    c = xn @ xn.T
    n = c.shape[0]
    return float((c.sum() - c.diag().sum()) / (n * (n - 1)))


def _mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


@torch.no_grad()
def fit_feature_mean_streaming(
    conn: VLMWanConnector, paths: list[str], limit: int
) -> dict:
    """Fit the raw VLM calibration mean while holding only one cache in RAM."""
    selected = paths[:limit] if limit > 0 else []
    if not selected:
        return {"n_caches": 0}
    total = torch.zeros(conn.n_tap_layers, conn.d_vlm, dtype=torch.float64)
    count = 0
    for path in selected:
        hidden = torch.load(path, map_location="cpu", weights_only=False)["hidden"]
        total += hidden.to(torch.float64).sum(dim=1)
        count += hidden.shape[1]
        del hidden
    conn.feature_mean.copy_((total / max(count, 1)).to(conn.feature_mean.dtype))
    return {
        "n_caches": len(selected),
        "n_tokens": count,
        "mean_abs_per_layer": [
            round(float(conn.feature_mean[i].abs().mean()), 4)
            for i in range(conn.n_tap_layers)
        ],
    }


@torch.no_grad()
def run_connector(conn: VLMWanConnector, recs: list[dict], device: str) -> torch.Tensor:
    outs = []
    for rec in recs:
        h = rec["hidden"].to(device, torch.float32).unsqueeze(0)
        r = rec["token_region"].to(device).unsqueeze(0)
        s = rec.get("stage_mask")
        s = s.to(device).unsqueeze(0) if s is not None else None
        outs.append(conn(h, r, s)[0])  # [N,d]
    return torch.stack(outs)  # [B,N,d]


def output_stats(name: str, out: torch.Tensor) -> dict:
    """out: [B,N,d] connector tokens for B clips."""
    flat = out.mean(dim=1)  # [B,d] mean token per clip
    tok_norm = float(out.norm(dim=-1).mean())
    cos_raw = pairwise_cos_mean(flat)
    cos_cent = pairwise_cos_mean(flat - flat.mean(dim=0, keepdim=True))
    # per-clip deviation from the grand-mean token field
    mean_field = out.mean(dim=0, keepdim=True)
    dev = float((out - mean_field).norm(dim=-1).mean())
    within_tok_cos = _mean([pairwise_cos_mean(clip) for clip in out])

    # Remove the per-clip common token and inspect only token-specific structure.
    # SVD is over [N,d], so its rank is at most N-1 after mean removal.
    residual_fracs: list[float] = []
    effective_ranks: list[float] = []
    stable_ranks: list[float] = []
    top1_energies: list[float] = []
    top5_energies: list[float] = []
    ranks_95: list[float] = []
    for clip in out.float():
        residual = clip - clip.mean(dim=0, keepdim=True)
        residual_fracs.append(float(residual.norm() / clip.norm().clamp_min(1e-12)))
        singular = torch.linalg.svdvals(residual)
        energy = singular.square()
        probs = energy / energy.sum().clamp_min(1e-20)
        effective_ranks.append(float(torch.exp(-(probs * probs.clamp_min(1e-20).log()).sum())))
        stable_ranks.append(float(energy.sum() / energy.max().clamp_min(1e-20)))
        top1_energies.append(float(probs[0]))
        top5_energies.append(float(probs[:5].sum()))
        ranks_95.append(float((probs.cumsum(0) < 0.95).sum() + 1))
    stats = {
        "token_norm": round(tok_norm, 2),
        "between_clip_cos_raw": round(cos_raw, 4),
        "between_clip_cos_centered": round(cos_cent, 4),
        "per_clip_deviation_norm": round(dev, 3),
        "deviation_frac_of_norm": round(dev / max(tok_norm, 1e-9), 4),
        "within_clip_token_cos": round(within_tok_cos, 4),
        "within_clip_residual_frac": round(_mean(residual_fracs), 6),
        "within_clip_effective_rank": round(_mean(effective_ranks), 3),
        "within_clip_stable_rank": round(_mean(stable_ranks), 3),
        "within_clip_top1_energy": round(_mean(top1_energies), 6),
        "within_clip_top5_energy": round(_mean(top5_energies), 6),
        "within_clip_rank95": round(_mean(ranks_95), 2),
    }
    logger.info("[%s] %s", name, stats)
    return stats


@torch.no_grad()
def input_composition(conn: VLMWanConnector, rec: dict, device: str) -> dict:
    h = rec["hidden"].to(device, torch.float32).unsqueeze(0)
    r = rec["token_region"].to(device).unsqueeze(0)
    s = rec.get("stage_mask")
    centered = h - conn.feature_mean.to(device)[None, :, None, :]
    proj = (
        torch.einsum("bltv,lvd->bltd", centered, conn.proj_w)
        + conn.proj_b[None, :, None, :]
    )
    comp = {
        "proj_content_norm": round(float(proj.norm(dim=-1).mean()), 2),
        "layer_emb_norm": round(float(conn.layer_emb.norm(dim=-1).mean()), 2),
        "region_emb_norm": round(float(conn.region_emb(r.long()).norm(dim=-1).mean()), 2),
    }
    if s is not None:
        s = s.to(device).unsqueeze(0)
        comp["stage_emb_norm"] = round(float(conn.stage_emb(s.long()).norm(dim=-1).mean()), 2)
    # content variance across tokens vs its own mean (is proj itself flat?)
    pm = proj.mean(dim=2, keepdim=True)
    comp["proj_token_spread_frac"] = round(
        float((proj - pm).norm(dim=-1).mean() / (proj.norm(dim=-1).mean() + 1e-9)), 4
    )
    logger.info("[input composition] %s", comp)
    return comp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", default="")
    p.add_argument("--cache-list", default="", help="Newline-separated absolute cache paths.")
    p.add_argument(
        "--metadata",
        default="",
        help="CSV with a vlm_feature column; avoids a slow recursive CephFS glob.",
    )
    p.add_argument("--vlm-base", default="", help="Base for relative metadata paths.")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument(
        "--calib-samples",
        type=int,
        default=0,
        help="Stream this many caches to fit feature_mean before random-init analysis.",
    )
    p.add_argument("--ckpt", default="")
    p.add_argument("--num-latents", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="")
    args = p.parse_args()

    if args.cache_list:
        with open(args.cache_list) as f:
            paths = [line.strip() for line in f if line.strip()]
    elif args.metadata:
        with open(args.metadata, newline="") as f:
            rels = [row["vlm_feature"] for row in csv.DictReader(f)]
        paths = [
            rel if os.path.isabs(rel) else os.path.join(args.vlm_base, rel)
            for rel in rels
        ]
    elif args.cache_root:
        paths = sorted(glob.glob(os.path.join(args.cache_root, "**", "*.pt"), recursive=True))
    else:
        p.error("one of --cache-root, --cache-list, or --metadata is required")
    paths = [path for path in paths if os.path.isfile(path)]
    if not paths:
        raise SystemExit("no cache files found")
    step = max(1, len(paths) // args.limit)
    picked = paths[::step][: args.limit]
    recs = [torch.load(x, map_location="cpu", weights_only=False) for x in picked]
    n_tap, _, d_vlm = recs[0]["hidden"].shape
    logger.info("loaded %d caches  n_tap=%d d_vlm=%d", len(recs), n_tap, d_vlm)

    report: dict = {}

    torch.manual_seed(0)
    conn = (
        VLMWanConnector(d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=3072, num_latents=args.num_latents)
        .to(args.device)
        .eval()
    )
    report["feature_mean_calibration"] = fit_feature_mean_streaming(
        conn, paths, args.calib_samples
    )
    logger.info("[feature mean] %s", report["feature_mean_calibration"])

    # --- 1/2: random init behavior ---
    out_rand = run_connector(conn, recs, args.device)
    report["random_init"] = output_stats("RANDOM INIT", out_rand)
    report["random_init_input_composition"] = input_composition(conn, recs[0], args.device)

    # zero-context sensitivity at random init
    # A content-null cache equals the calibration mean, because the connector
    # subtracts feature_mean before projection.
    null_hidden = conn.feature_mean[:, None, :].expand_as(recs[0]["hidden"]).clone()
    zrec = {
        "hidden": null_hidden,
        "token_region": recs[0]["token_region"],
        "stage_mask": recs[0].get("stage_mask"),
    }
    with torch.no_grad():
        out_zero = run_connector(conn, [zrec], args.device)[0]
    delta_zero = float((out_rand[0] - out_zero).norm(dim=-1).mean())
    report["random_init"]["delta_vs_zero_context"] = round(delta_zero, 3)
    logger.info(
        "[RANDOM INIT] ||out(real) - out(zero-context)|| = %.3f (vs token norm %.2f)",
        delta_zero,
        report["random_init"]["token_norm"],
    )

    # --- 3/4: trained checkpoint ---
    if args.ckpt:
        from safetensors.torch import load_file

        sd = load_file(args.ckpt)
        gates = sorted((k, float(v)) for k, v in sd.items() if k.endswith(".cross_attn.gate"))
        report["gates"] = {k: round(v, 6) for k, v in gates}
        gabs = [abs(v) for _, v in gates]
        if gates:
            logger.info(
                "[TRAINED] gates mean|g|=%.2e max|g|=%.2e values=%s",
                sum(gabs) / len(gabs),
                max(gabs),
                [round(v, 5) for _, v in gates],
            )
        else:
            logger.info("[TRAINED] no legacy scalar gates (out_vlm branch topology)")

        conn_sd = {
            k[len(CONNECTOR_PREFIX) :]: v for k, v in sd.items() if k.startswith(CONNECTOR_PREFIX)
        }
        missing, unexpected = conn.load_state_dict(conn_sd, strict=False)
        logger.info("connector load: missing=%s unexpected=%s", missing, unexpected)
        conn = conn.to(args.device).eval()
        out_tr = run_connector(conn, recs, args.device)
        report["trained"] = output_stats("TRAINED", out_tr)
        report["trained_input_composition"] = input_composition(conn, recs[0], args.device)

        # how far did training move the connector? compare param norms vs a fresh init
        torch.manual_seed(0)
        fresh = VLMWanConnector(
            d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=3072, num_latents=args.num_latents
        )
        drift = {}
        fresh_sd = fresh.state_dict()
        for k in ("proj_w", "latents", "layer_emb"):
            tr, fr = conn_sd[k].float(), fresh_sd[k].float()
            drift[k] = {
                "trained_norm": round(float(tr.norm()), 3),
                "init_norm": round(float(fr.norm()), 3),
            }
        report["param_drift"] = drift
        logger.info("[TRAINED] param norms vs fresh-init norms: %s", drift)

        # k_vlm/v_vlm: trained vs default-init statistics
        kv = {}
        for name in ("k_vlm", "v_vlm"):
            ws = [v.float() for k, v in sd.items() if f".cross_attn.{name}.weight" in k]
            if ws:
                kv[name] = {
                    "mean_norm": round(float(torch.stack([w.norm() for w in ws]).mean()), 2),
                    "n": len(ws),
                }
        report["branch_kv"] = kv
        logger.info("[TRAINED] branch k/v norms: %s", kv)

    print("\n===== CONNECTOR FORENSICS REPORT =====")
    print(json.dumps(report, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
