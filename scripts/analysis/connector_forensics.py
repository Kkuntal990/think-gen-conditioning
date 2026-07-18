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
def fit_feature_mean_streaming(conn: VLMWanConnector, paths: list[str], limit: int) -> dict:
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
            round(float(conn.feature_mean[i].abs().mean()), 4) for i in range(conn.n_tap_layers)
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
    # centered within-clip cos + RAW-matrix effective rank (O1: cone vs rank-1)
    within_tok_cos_cent = _mean(
        [pairwise_cos_mean(clip - clip.mean(dim=0, keepdim=True)) for clip in out]
    )
    raw_effranks = []
    for clip in out.float():
        energy = torch.linalg.svdvals(clip).square()
        probs = energy / energy.sum().clamp_min(1e-20)
        raw_effranks.append(float(torch.exp(-(probs * probs.clamp_min(1e-20).log()).sum())))
    stats = {
        "token_norm": round(tok_norm, 2),
        "between_clip_cos_raw": round(cos_raw, 4),
        "between_clip_cos_centered": round(cos_cent, 4),
        "per_clip_deviation_norm": round(dev, 3),
        "deviation_frac_of_norm": round(dev / max(tok_norm, 1e-9), 4),
        "within_clip_token_cos": round(within_tok_cos, 4),
        "within_clip_token_cos_centered": round(within_tok_cos_cent, 4),
        "raw_effective_rank": round(_mean(raw_effranks), 3),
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
def traced_forward(
    conn: VLMWanConnector, rec: dict, device: str
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Reimplement the connector forward, exposing per-sublayer latents + attn rows.

    Returns ``(stages, attn_weights, context)``: ``stages`` maps stage name ->
    latents ``[N, d]`` after that sublayer; ``attn_weights`` has one ``[N, S]``
    head-averaged cross-attention matrix per resampler block; ``context`` is the
    post-in_norm ``[S, d]`` key/value context. Mirrors ``VLMWanConnector.forward``
    (validated against it by the caller).
    """
    h = rec["hidden"].to(device, torch.float32).unsqueeze(0)
    r = rec["token_region"].to(device).unsqueeze(0)
    s = rec.get("stage_mask")
    s = s.to(device).unsqueeze(0) if s is not None else None

    b, layers, t, _ = h.shape
    hidden = h - conn.feature_mean.to(h.dtype)[None, :, None, :]
    x = torch.einsum("bltv,lvd->bltd", hidden, conn.proj_w) + conn.proj_b[None, :, None, :]
    x = x + conn.layer_emb[None, :, None, :]
    x = x + conn.region_emb(r.long())[:, None, :, :]
    if s is not None:
        x = x + conn.stage_emb(s.long())[:, None, :, :]
    x = conn.in_norm(x)
    context = x.reshape(b, layers * t, conn.d_dit)

    latents = conn.latents.unsqueeze(0).expand(b, -1, -1).contiguous()
    stages: dict[str, torch.Tensor] = {}
    attns: list[torch.Tensor] = []
    for i, block in enumerate(conn.blocks):
        q = block.norm_lat(latents)
        kv = block.norm_ctx(context)
        attn_out, attn_w = block.cross_attn(q, kv, kv, need_weights=True, average_attn_weights=True)
        attns.append(attn_w[0])  # [N, S]
        latents = latents + attn_out
        stages[f"block{i}_after_cross"] = latents[0].clone()
        sa = block.norm_self(latents)
        latents = latents + block.self_attn(sa, sa, sa, need_weights=False)[0]
        stages[f"block{i}_after_self"] = latents[0].clone()
        latents = latents + block.ff(block.norm_ff(latents))
        stages[f"block{i}_after_ff"] = latents[0].clone()
    stages["out_norm"] = conn.out_norm(latents)[0]
    return stages, attns, context[0]


@torch.no_grad()
def sublayer_attention_forensics(
    conn: VLMWanConnector, recs: list[dict], device: str, name: str
) -> dict:
    """O2: localize the collapse (which sublayer aligns the tokens) and test the
    sink hypothesis (do all 128 latents read the same attention row?)."""
    stage_cos: dict[str, list[float]] = {}
    stage_cos_cent: dict[str, list[float]] = {}
    row_overlap: list[list[float]] = []
    attn_entropy: list[list[float]] = []
    top1_mass: list[list[float]] = []
    key_norm_ratio: list[float] = []
    for rec in recs:
        stages, attns, context = traced_forward(conn, rec, device)
        for k, lat in stages.items():
            stage_cos.setdefault(k, []).append(pairwise_cos_mean(lat))
            stage_cos_cent.setdefault(k, []).append(
                pairwise_cos_mean(lat - lat.mean(dim=0, keepdim=True))
            )
        per_block_overlap, per_block_ent, per_block_top1 = [], [], []
        for i, a in enumerate(attns):  # a: [N, S] rows sum to 1
            per_block_overlap.append(pairwise_cos_mean(a))
            ent = -(a.clamp_min(1e-12) * a.clamp_min(1e-12).log()).sum(dim=-1)
            per_block_ent.append(float(ent.mean() / torch.log(torch.tensor(float(a.shape[-1])))))
            per_block_top1.append(float(a.max(dim=-1).values.mean()))
            # key norms as the cross-attn actually sees them: k = norm_ctx(ctx) @ Wk^T
            blk = conn.blocks[i]
            wk = blk.cross_attn.in_proj_weight[conn.d_dit : 2 * conn.d_dit]
            bk = blk.cross_attn.in_proj_bias
            bk = bk[conn.d_dit : 2 * conn.d_dit] if bk is not None else None
            k = torch.nn.functional.linear(blk.norm_ctx(context), wk, bk)
            kn = k.norm(dim=-1)
            key_norm_ratio.append(float(kn.max() / kn.median().clamp_min(1e-9)))
        row_overlap.append(per_block_overlap)
        attn_entropy.append(per_block_ent)
        top1_mass.append(per_block_top1)

    n_blocks = len(conn.blocks)
    result = {
        "stage_within_cos": {k: round(_mean(v), 4) for k, v in stage_cos.items()},
        "stage_within_cos_centered": {k: round(_mean(v), 4) for k, v in stage_cos_cent.items()},
        "attn_row_overlap": [round(_mean([c[i] for c in row_overlap]), 4) for i in range(n_blocks)],
        "attn_entropy_normalized": [
            round(_mean([c[i] for c in attn_entropy]), 4) for i in range(n_blocks)
        ],
        "attn_top1_key_mass": [round(_mean([c[i] for c in top1_mass]), 5) for i in range(n_blocks)],
        "key_norm_max_over_median": round(_mean(key_norm_ratio), 2),
        "latent_query_pairwise_cos": round(pairwise_cos_mean(conn.latents.detach()), 4),
    }
    logger.info("[%s sublayer/attention] %s", name, result)
    return result


@torch.no_grad()
def input_composition(conn: VLMWanConnector, rec: dict, device: str) -> dict:
    h = rec["hidden"].to(device, torch.float32).unsqueeze(0)
    r = rec["token_region"].to(device).unsqueeze(0)
    s = rec.get("stage_mask")
    centered = h - conn.feature_mean.to(device)[None, :, None, :]
    proj = torch.einsum("bltv,lvd->bltd", centered, conn.proj_w) + conn.proj_b[None, :, None, :]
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
        paths = [rel if os.path.isabs(rel) else os.path.join(args.vlm_base, rel) for rel in rels]
    elif args.cache_root:
        paths = sorted(glob.glob(os.path.join(args.cache_root, "**", "*.pt"), recursive=True))
    else:
        p.error("one of --cache-root, --cache-list, or --metadata is required")
    # Subsample BEFORE the existence filter: stat-scanning all ~100k metadata paths
    # over cephfs is a ~45-min MDS crawl (ceph_mdsc_wait_request). Stride to a 3x
    # oversample, isfile only those ~3*limit candidates, keep the first `limit`.
    oversample = max(args.limit, 1) * 3
    step = max(1, len(paths) // oversample)
    candidates = paths[::step][:oversample]
    picked = [path for path in candidates if os.path.isfile(path)][: args.limit]
    if not picked:
        raise SystemExit("no cache files found")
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
    ckpt_sd = None
    if args.ckpt:
        from safetensors.torch import load_file

        ckpt_sd = load_file(args.ckpt)
        # feature_mean is a fitted CALIBRATION buffer, not a trained param — reuse the
        # checkpoint's for the random-init baseline too, so both columns see the same
        # (massive-activation-free) centering and differ only in trained weights.
        fm_key = CONNECTOR_PREFIX + "feature_mean"
        if fm_key in ckpt_sd:
            conn.feature_mean.copy_(ckpt_sd[fm_key].to(conn.feature_mean.dtype))
            report["feature_mean_calibration"] = {
                "source": "checkpoint",
                "abs_mean": round(float(conn.feature_mean.abs().mean()), 4),
            }
            assert float(conn.feature_mean.abs().sum()) > 0, "ckpt feature_mean is all-zero"
            logger.info("[feature mean] from ckpt: %s", report["feature_mean_calibration"])
    if "feature_mean_calibration" not in report:
        # Checkpoints do NOT carry the buffer (export_trainable_state_dict keeps only
        # trainable params) — fit from the loaded caches; without this the trained
        # column would run under the wrong preprocessing (trained centered, run raw).
        n_calib, n_tok = conn.fit_feature_mean(rec["hidden"] for rec in recs)
        report["feature_mean_calibration"] = {
            "source": f"refit from the {n_calib} loaded caches ({n_tok} tokens)",
            "abs_mean": round(float(conn.feature_mean.abs().mean()), 4),
        }
        logger.info("[feature mean] %s", report["feature_mean_calibration"])

    # --- 1/2: random init behavior ---
    out_rand = run_connector(conn, recs, args.device)
    report["random_init"] = output_stats("RANDOM INIT", out_rand)
    report["random_init_input_composition"] = input_composition(conn, recs[0], args.device)

    # traced_forward must reproduce the real forward before we trust its internals
    stages0, _, _ = traced_forward(conn, recs[0], args.device)
    trace_err = float((stages0["out_norm"] - out_rand[0]).norm() / out_rand[0].norm())
    assert trace_err < 1e-4, f"traced_forward diverges from forward: rel err {trace_err}"
    logger.info("traced_forward consistency: rel err %.2e", trace_err)

    n_trace = min(8, len(recs))
    report["random_init_sublayer"] = sublayer_attention_forensics(
        conn, recs[:n_trace], args.device, "RANDOM INIT"
    )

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
        sd = ckpt_sd
        assert sd is not None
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
        report["trained_sublayer"] = sublayer_attention_forensics(
            conn, recs[:n_trace], args.device, "TRAINED"
        )
        # did the learned latent QUERIES themselves collapse, vs their init?
        torch.manual_seed(0)
        init_lat = VLMWanConnector(
            d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=3072, num_latents=args.num_latents
        ).latents.detach()
        report["latent_queries"] = {
            "init_pairwise_cos": round(pairwise_cos_mean(init_lat), 4),
            "trained_pairwise_cos": round(pairwise_cos_mean(conn.latents.detach().cpu()), 4),
            "drift_norm_frac": round(
                float((conn.latents.detach().cpu() - init_lat).norm() / init_lat.norm()), 3
            ),
        }
        logger.info("[latent queries] %s", report["latent_queries"])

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
