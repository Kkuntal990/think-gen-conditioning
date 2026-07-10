"""Full-pipeline probes on the REAL Wan2.2-TI2V-5B (A6000-friendly).

Two probes, one model load:

DOSE (--mode dose): instrument every injected DecoupledVLMCrossAttn during a
real training-style forward on a real clip+cache:
  * ||attn_text|| vs ||attn_vlm|| per block, the trained gate value, and the
    effective dose ratio ||g*attn_vlm|| / ||attn_text||;
  * the same with gates FORCED to 1.0 -> is the branch magnitude-compatible
    (can WAN receive the signal at all)?
  * attention entropy of the video queries over the 128 VLM tokens (uniform
    ~= mean-pooling ~= no selective reading) vs over the umT5 text tokens;
  * norm of the umT5 context y vs the VLM tokens at the interface.

GRAD (--mode grad): gradient-starvation quantification at INIT (fresh connector
+ branches, DiT frozen = bridge mode). For each gate init in --gate-inits, run
forward+backward on a real clip and log grad norms per param group:
  gate | k_vlm/v_vlm | connector.proj_w | connector.latents | connector.blocks.
Directly measures the chicken-and-egg: at g=0 upstream grads must be ~0; shows
what a nonzero init buys. Uses fixed seeds so runs are comparable.

Usage (helper pod, after DiffSynth install + source staging):
  PYTHONPATH=/outputs/think-gen-analysis-src/src python pipe_probe.py \
    --ds-dir /workspace/DiffSynth-Studio --mode dose,grad \
    --cache-root /outputs/vbvr/vlm_cache/qwen3vl8b-planning-100k \
    --base-path /outputs/vbvr \
    --ckpt /outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond-lora/step-24976.safetensors \
    --num-frames 41 --n-clips 3
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import sys

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONNECTOR_PREFIX = "pipe.vlm_conditioner.connector."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ds-dir", required=True)
    p.add_argument("--mode", default="dose,grad")
    p.add_argument("--cache-root", required=True)
    p.add_argument(
        "--cache-list",
        default="",
        help="File with newline-separated .pt paths — skips the recursive "
        "glob (which is pathologically slow over the 100k tree on cephfs).",
    )
    p.add_argument("--base-path", default="/outputs/vbvr")
    p.add_argument("--model-dir", default="/outputs/models/Wan2.2-TI2V-5B")
    p.add_argument("--ckpt", default="", help="trained checkpoint for DOSE (optional)")
    p.add_argument("--n-clips", type=int, default=3)
    p.add_argument("--num-frames", type=int, default=41)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--num-latents", type=int, default=128)
    p.add_argument("--gate-inits", default="0,0.1,0.5")
    p.add_argument("--out", default="")
    return p.parse_args()


def entropy_of_attn(q: "torch.Tensor", k: "torch.Tensor", num_heads: int) -> float:
    """Mean softmax entropy (nats) of q attending over k, computed manually."""
    import torch

    b, sq, d = q.shape
    dh = d // num_heads
    qh = q.view(b, sq, num_heads, dh).transpose(1, 2).float()
    kh = k.view(b, k.shape[1], num_heads, dh).transpose(1, 2).float()
    # subsample queries to keep memory sane
    idx = torch.linspace(0, sq - 1, steps=min(sq, 256)).long().to(q.device)
    logits = qh[:, :, idx] @ kh.transpose(-2, -1) / math.sqrt(dh)
    probs = logits.softmax(dim=-1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    return float(ent.mean())


def main() -> None:
    args = parse_args()
    import torch

    from think_gen.connector import VLMWanConnector
    from think_gen.wan_patch import (
        default_inject_layers,
        patch_wan_pipeline,
        set_vlm_conditioning_trainable,
    )

    md = args.model_dir
    model_paths = json.dumps(
        [
            [f"{md}/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)],
            f"{md}/models_t5_umt5-xxl-enc-bf16.pth",
            f"{md}/Wan2.2_VAE.pth",
        ]
    )
    sys.path.insert(0, os.path.join(args.ds_dir, "examples/wanvideo/model_training"))
    from train import WanTrainingModule

    logger.info("Building WanTrainingModule (TI2V-5B bf16) ...")
    module = WanTrainingModule(
        model_paths=model_paths,
        tokenizer_path=f"{md}/google/umt5-xxl",
        trainable_models="dit",
        extra_inputs="input_image,vlm_feature",
        use_gradient_checkpointing=True,
        task="sft",
        device="cuda",
    )
    pipe = module.pipe
    dev, dt = pipe.device, pipe.torch_dtype

    if args.cache_list:
        with open(args.cache_list) as f:
            caches = [ln.strip() for ln in f if ln.strip()]
    else:
        caches = sorted(glob.glob(os.path.join(args.cache_root, "**", "*.pt"), recursive=True))
    if not caches:
        raise SystemExit(f"no caches under {args.cache_root}")
    step = max(1, len(caches) // args.n_clips)
    picked = caches[::step][: args.n_clips]
    sample = torch.load(picked[0], map_location="cpu", weights_only=False)
    n_tap, _, d_vlm = sample["hidden"].shape
    logger.info("caches=%d picked=%d n_tap=%d d_vlm=%d", len(caches), len(picked), n_tap, d_vlm)

    torch.manual_seed(0)
    connector = VLMWanConnector(
        d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=pipe.dit.dim, num_latents=args.num_latents
    ).to(dev, dt)
    inject = default_inject_layers(len(pipe.dit.blocks))
    patch_wan_pipeline(pipe, connector, inject_layers=inject)
    for i in inject:
        pipe.dit.blocks[i].cross_attn.to(dev, dt)
    branches = [pipe.dit.blocks[i].cross_attn for i in inject]

    if args.ckpt:
        from safetensors.torch import load_file

        sd = load_file(args.ckpt)
        conn_sd = {
            k[len(CONNECTOR_PREFIX) :]: v for k, v in sd.items() if k.startswith(CONNECTOR_PREFIX)
        }
        connector.load_state_dict(conn_sd, strict=True)
        # branch params live under blocks.N.cross_attn.{k_vlm,v_vlm,norm_k_vlm,gate}
        dit_sd = {
            k: v
            for k, v in sd.items()
            if ".cross_attn.k_vlm" in k
            or ".cross_attn.v_vlm" in k
            or ".cross_attn.norm_k_vlm" in k
            or k.endswith(".cross_attn.gate")
        }
        missing, unexpected = pipe.dit.load_state_dict(dit_sd, strict=False)
        logger.info(
            "ckpt loaded: connector strict-ok; branch tensors=%d unexpected=%d "
            "(LoRA adapters NOT fused — dose ratios unaffected to first order)",
            len(dit_sd),
            len(unexpected),
        )

    # --- dataset over the picked clips (real video + cache) ---
    import csv as _csv

    work = "/tmp/probe_work"
    os.makedirs(work, exist_ok=True)
    meta = os.path.join(work, "meta.csv")
    with open(meta, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["video", "prompt", "vlm_feature"])
        w.writeheader()
        for c in picked:
            rec = torch.load(c, map_location="cpu", weights_only=False)
            w.writerow(
                {
                    "video": rec["video"],
                    "prompt": rec["prompt"],
                    "vlm_feature": os.path.relpath(c, args.base_path),
                }
            )

    def load_feat(rel: str):
        t = torch.load(os.path.join(args.base_path, rel), map_location="cpu", weights_only=False)
        feat = {"hidden": t["hidden"], "token_region": t["token_region"]}
        if t.get("stage_mask") is not None:
            feat["stage_mask"] = t["stage_mask"]
        return feat

    from diffsynth.core import UnifiedDataset

    dataset = UnifiedDataset(
        base_path=args.base_path,
        metadata_path=meta,
        data_file_keys=["video", "vlm_feature"],
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.base_path,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            height_division_factor=16,
            width_division_factor=16,
        ),
        special_operator_map={"vlm_feature": load_feat},
    )

    report: dict = {"inject_layers": inject}

    # ================= DOSE =================
    if "dose" in args.mode:
        stats: dict[int, dict] = {}

        def make_instrumented(branch, idx):
            orig_forward = branch.forward

            def instrumented(x, y):
                orig = branch.orig
                if branch.vlm_tokens is None:
                    return orig_forward(x, y)
                q = orig.norm_q(orig.q(x))
                k = orig.norm_k(orig.k(y))
                v = orig.v(y)
                attn_text = orig.attn(q, k, v)
                tokens = branch.vlm_tokens
                if tokens.shape[0] == 1 and q.shape[0] > 1:
                    tokens = tokens.expand(q.shape[0], -1, -1)
                k_vlm = branch.norm_k_vlm(branch.k_vlm(tokens))
                v_vlm = branch.v_vlm(tokens)
                attn_vlm = orig.attn(q, k_vlm, v_vlm)
                g = float(branch.gate.detach().abs())
                at, av = float(attn_text.norm()), float(attn_vlm.norm())
                s = stats.setdefault(idx, {"n": 0})
                s["n"] += 1
                s["attn_text_norm"] = s.get("attn_text_norm", 0) + at
                s["attn_vlm_norm"] = s.get("attn_vlm_norm", 0) + av
                s["gate"] = g
                if s["n"] == 1:  # entropy once per block (expensive-ish)
                    s["vlm_attn_entropy"] = entropy_of_attn(q, k_vlm, branch.num_heads)
                    s["text_attn_entropy"] = entropy_of_attn(q, k, branch.num_heads)
                    s["uniform_entropy_vlm"] = math.log(k_vlm.shape[1])
                    s["y_text_ctx_norm"] = float(k.norm(dim=-1).mean())
                    s["vlm_tok_norm"] = float(tokens.norm(dim=-1).mean())
                return orig.o(attn_text + branch.gate * attn_vlm)

            return instrumented

        for i, br in zip(inject, branches):
            br.forward = make_instrumented(br, i)

        module.eval()
        torch.manual_seed(42)
        with torch.no_grad():
            data = dataset[0]
            _ = module.forward(data)

        dose = {}
        for i in inject:
            s = stats[i]
            n = s["n"]
            at, av = s["attn_text_norm"] / n, s["attn_vlm_norm"] / n
            dose[i] = {
                "gate": round(s["gate"], 6),
                "attn_text_norm": round(at, 2),
                "attn_vlm_norm": round(av, 2),
                "dose_ratio": round(s["gate"] * av / max(at, 1e-9), 6),
                "forced_g1_ratio": round(av / max(at, 1e-9), 4),
                "vlm_attn_entropy": round(s["vlm_attn_entropy"], 3),
                "vlm_uniform_entropy": round(s["uniform_entropy_vlm"], 3),
                "text_attn_entropy": round(s["text_attn_entropy"], 3),
                "text_ctx_norm": round(s["y_text_ctx_norm"], 2),
                "vlm_tok_norm": round(s["vlm_tok_norm"], 2),
            }
            logger.info("[DOSE] block %d: %s", i, dose[i])
        report["dose"] = dose

        for br in branches:  # restore
            br.forward = type(br).forward.__get__(br)

    # ================= GRAD =================
    if "grad" in args.mode:
        # fresh init (probe the TRAINING dynamics, not the trained ckpt)
        torch.manual_seed(0)
        fresh = VLMWanConnector(
            d_vlm=d_vlm,
            n_tap_layers=n_tap,
            d_dit=pipe.dit.dim,
            num_latents=args.num_latents,
        ).to(dev, dt)
        pipe.vlm_conditioner.connector = fresh
        connector = fresh
        for br in branches:
            br.k_vlm.reset_parameters()
            br.v_vlm.reset_parameters()
        set_vlm_conditioning_trainable(module)
        # re-register conditioner connector params trainable (it sits on pipe)
        for p_ in connector.parameters():
            p_.requires_grad_(True)

        def group_grad_norms() -> dict:
            groups = {
                "gate": [],
                "k_vlm": [],
                "v_vlm": [],
                "proj_w": [],
                "latents": [],
                "resampler": [],
            }
            for br in branches:
                if br.gate.grad is not None:
                    groups["gate"].append(br.gate.grad.norm())
                for gname, m in (("k_vlm", br.k_vlm), ("v_vlm", br.v_vlm)):
                    for p_ in m.parameters():
                        if p_.grad is not None:
                            groups[gname].append(p_.grad.norm())
            if connector.proj_w.grad is not None:
                groups["proj_w"].append(connector.proj_w.grad.norm())
            if connector.latents.grad is not None:
                groups["latents"].append(connector.latents.grad.norm())
            for p_ in connector.blocks.parameters():
                if p_.grad is not None:
                    groups["resampler"].append(p_.grad.norm())
            out = {}
            for gname, vals in groups.items():
                out[gname] = float(torch.stack(vals).norm()) if vals else 0.0
            return out

        module.train()
        grad_report = {}
        for ginit in [float(x) for x in args.gate_inits.split(",")]:
            with torch.no_grad():
                for br in branches:
                    br.gate.fill_(ginit)
            runs = []
            for rep in range(2):
                torch.manual_seed(100 + rep)  # same noise/timestep across ginits
                for p_ in module.parameters():
                    p_.grad = None
                data = dataset[rep % len(picked)]
                loss = module.forward(data)
                loss.backward()
                g = group_grad_norms()
                g["loss"] = round(float(loss.detach()), 5)
                runs.append(g)
            agg = {k: round(sum(r[k] for r in runs) / len(runs), 8) for k in runs[0]}
            grad_report[str(ginit)] = agg
            logger.info("[GRAD] gate_init=%s -> %s", ginit, agg)
        report["grad"] = grad_report

    print("\n===== PIPE PROBE REPORT =====")
    print(json.dumps(report, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
