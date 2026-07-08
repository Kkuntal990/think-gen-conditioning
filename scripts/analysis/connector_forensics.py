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

Usage:
  PYTHONPATH=/outputs/think-gen-analysis-src/src python connector_forensics.py \
      --cache-root /outputs/vbvr-bench/vlm_cache --limit 24 \
      --ckpt /outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-lora/step-24976.safetensors
"""

from __future__ import annotations

import argparse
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
    within_tok_cos = pairwise_cos_mean(out[0])  # 128 tokens of clip 0: distinct?
    stats = {
        "token_norm": round(tok_norm, 2),
        "between_clip_cos_raw": round(cos_raw, 4),
        "between_clip_cos_centered": round(cos_cent, 4),
        "per_clip_deviation_norm": round(dev, 3),
        "deviation_frac_of_norm": round(dev / max(tok_norm, 1e-9), 4),
        "within_clip_token_cos": round(within_tok_cos, 4),
    }
    logger.info("[%s] %s", name, stats)
    return stats


@torch.no_grad()
def input_composition(conn: VLMWanConnector, rec: dict, device: str) -> dict:
    h = rec["hidden"].to(device, torch.float32).unsqueeze(0)
    r = rec["token_region"].to(device).unsqueeze(0)
    s = rec.get("stage_mask")
    proj = torch.einsum("bltv,lvd->bltd", h, conn.proj_w) + conn.proj_b[None, :, None, :]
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
    p.add_argument("--cache-root", required=True)
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--ckpt", default="")
    p.add_argument("--num-latents", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="")
    args = p.parse_args()

    paths = sorted(glob.glob(os.path.join(args.cache_root, "**", "*.pt"), recursive=True))
    step = max(1, len(paths) // args.limit)
    picked = paths[::step][: args.limit]
    recs = [torch.load(x, map_location="cpu", weights_only=False) for x in picked]
    n_tap, _, d_vlm = recs[0]["hidden"].shape
    logger.info("loaded %d caches  n_tap=%d d_vlm=%d", len(recs), n_tap, d_vlm)

    report: dict = {}

    torch.manual_seed(0)
    conn = VLMWanConnector(d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=3072,
                           num_latents=args.num_latents).to(args.device).eval()

    # --- 1/2: random init behavior ---
    out_rand = run_connector(conn, recs, args.device)
    report["random_init"] = output_stats("RANDOM INIT", out_rand)
    report["random_init_input_composition"] = input_composition(conn, recs[0], args.device)

    # zero-context sensitivity at random init
    zrec = {
        "hidden": torch.zeros_like(recs[0]["hidden"]),
        "token_region": recs[0]["token_region"],
        "stage_mask": recs[0].get("stage_mask"),
    }
    with torch.no_grad():
        out_zero = run_connector(conn, [zrec], args.device)[0]
    delta_zero = float((out_rand[0] - out_zero).norm(dim=-1).mean())
    report["random_init"]["delta_vs_zero_context"] = round(delta_zero, 3)
    logger.info("[RANDOM INIT] ||out(real) - out(zero-context)|| = %.3f "
                "(vs token norm %.2f)", delta_zero, report["random_init"]["token_norm"])

    # --- 3/4: trained checkpoint ---
    if args.ckpt:
        from safetensors.torch import load_file

        sd = load_file(args.ckpt)
        gates = sorted(
            (k, float(v)) for k, v in sd.items() if k.endswith(".cross_attn.gate")
        )
        report["gates"] = {k: round(v, 6) for k, v in gates}
        gabs = [abs(v) for _, v in gates]
        logger.info("[TRAINED] gates mean|g|=%.2e max|g|=%.2e values=%s",
                    sum(gabs) / len(gabs), max(gabs),
                    [round(v, 5) for _, v in gates])

        conn_sd = {
            k[len(CONNECTOR_PREFIX):]: v for k, v in sd.items()
            if k.startswith(CONNECTOR_PREFIX)
        }
        missing, unexpected = conn.load_state_dict(conn_sd, strict=False)
        logger.info("connector load: missing=%s unexpected=%s", missing, unexpected)
        conn = conn.to(args.device).eval()
        out_tr = run_connector(conn, recs, args.device)
        report["trained"] = output_stats("TRAINED", out_tr)
        report["trained_input_composition"] = input_composition(conn, recs[0], args.device)

        # how far did training move the connector? compare param norms vs a fresh init
        torch.manual_seed(0)
        fresh = VLMWanConnector(d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=3072,
                                num_latents=args.num_latents)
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
            ws = [v.float() for k, v in sd.items()
                  if f".cross_attn.{name}.weight" in k]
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
