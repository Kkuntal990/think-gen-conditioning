"""Overfit smoke test: does the VLM→WAN conditioning path actually learn?

First end-to-end validation of Approach B on the REAL Wan2.2-TI2V-5B. We reuse
DiffSynth's ``WanTrainingModule`` (so VAE encode, flow-matching loss, and the
TI2V first-frame conditioning are its tested code), then:

1. build the module with ``trainable_models="dit"`` + ``extra_inputs=
   "input_image,vlm_feature"`` (input_image = TI2V conditioning; vlm_feature =
   our cached features, carried through ``parse_extra_inputs``'s passthrough);
2. ``patch_wan_pipeline`` to add the gated VLM cross-attn branch + connector;
3. ``set_vlm_conditioning_trainable`` to freeze the 5B DiT and train ONLY the
   connector + new branch params;
4. overfit a couple of cached clips for N steps.

Success = the flow-matching loss drops AND the zero-init gates move off zero
(proof the connector is actually used). Run on one A100-80GB.

    PYTHONPATH=/workspace/think-gen/src python scripts/train/overfit_vlm_cond.py \
        --ds-dir /workspace/DiffSynth-Studio \
        --base-path /outputs/vbvr \
        --cache-dir vlm_cache/smoke-qwen3vl8b-planning \
        --model-dir /outputs/models/Wan2.2-TI2V-5B \
        --steps 100 --height 384 --width 384 --num-frames 41
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ds-dir", required=True, help="DiffSynth-Studio clone (for train.py).")
    p.add_argument("--base-path", default="/outputs/vbvr", help="VBVR root (paths resolve here).")
    p.add_argument(
        "--cache-dir",
        default="vlm_cache/smoke-qwen3vl8b-planning",
        help="VLM cache dir, relative to --base-path.",
    )
    p.add_argument("--model-dir", default="/outputs/models/Wan2.2-TI2V-5B")
    p.add_argument("--work", default="/workspace/overfit", help="Scratch dir for the metadata csv.")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--num-frames", type=int, default=41)
    p.add_argument("--num-latents", type=int, default=128)
    p.add_argument("--inject-layers", default="", help="Comma indices (default: first ~1/3).")
    p.add_argument("--no-center", action="store_true", help="Disable feature centering (ablation).")
    p.add_argument(
        "--disable-vlm",
        action="store_true",
        help="NO-VLM CONTROL: identical run but the VLM branch never fires (features "
        "withheld) → the baseline loss curve to compare loss(VLM) < loss(control).",
    )
    p.add_argument(
        "--fixed-timestep",
        action="store_true",
        help="Seed each step identically so timestep+noise are fixed (comparable loss).",
    )
    p.add_argument("--tag", default="vlm", help="Label for logs/metrics (e.g. vlm vs control).")
    p.add_argument("--max-clips", type=int, default=0, help="Cap discovered caches (0 = all).")
    p.add_argument(
        "--anchor",
        action="store_true",
        help="Enable the S2 anchor losses (align+disp+vicreg) on the connector output "
        "and wrap forward to add the aux loss — validates it backprops before A100s.",
    )
    p.add_argument(
        "--anchor-warmup", type=int, default=5, help="Disp warmup steps (small for overfit)."
    )
    p.add_argument(
        "--cond-dropout",
        action="store_true",
        help="Exercise the S2 condition-dropout table on the handful of overfit clips.",
    )
    return p.parse_args()


def main() -> None:
    import torch

    from think_gen.connector import VLMWanConnector
    from think_gen.wan_patch import (
        default_inject_layers,
        patch_wan_pipeline,
        set_vlm_conditioning_trainable,
    )

    args = parse_args()
    md = args.model_dir
    # parse_model_configs json.loads() this, so pass a JSON STRING (as the CLI does).
    model_paths = json.dumps(
        [
            [f"{md}/diffusion_pytorch_model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)],
            f"{md}/models_t5_umt5-xxl-enc-bf16.pth",
            f"{md}/Wan2.2_VAE.pth",
        ]
    )
    tokenizer_path = f"{md}/google/umt5-xxl"

    sys.path.insert(0, os.path.join(args.ds_dir, "examples/wanvideo/model_training"))
    from train import WanTrainingModule  # DiffSynth example module

    logger.info("Building WanTrainingModule (TI2V-5B, bf16) ...")
    module = WanTrainingModule(
        model_paths=model_paths,
        tokenizer_path=tokenizer_path,
        trainable_models="dit",  # re-frozen below by set_vlm_conditioning_trainable
        extra_inputs="input_image,vlm_feature",
        use_gradient_checkpointing=True,
        task="sft",
        device="cuda",
    )
    pipe = module.pipe
    dev, dt = pipe.device, pipe.torch_dtype
    logger.info("Pipe ready: dim=%d blocks=%d dtype=%s", pipe.dit.dim, len(pipe.dit.blocks), dt)

    # --- discover caches, infer connector dims from one ---
    cache_root = os.path.join(args.base_path, args.cache_dir)
    caches = sorted(glob.glob(os.path.join(cache_root, "**", "*.pt"), recursive=True))
    if not caches:
        raise SystemExit(f"no caches under {cache_root}")
    if args.max_clips > 0:
        caches = caches[: args.max_clips]
    sample = torch.load(caches[0], map_location="cpu", weights_only=False)
    n_tap, _, d_vlm = sample["hidden"].shape
    logger.info(
        "Found %d caches; hidden=%s n_tap=%d d_vlm=%d",
        len(caches),
        tuple(sample["hidden"].shape),
        n_tap,
        d_vlm,
    )

    connector = VLMWanConnector(
        d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=pipe.dit.dim, num_latents=args.num_latents
    ).to(dev, dt)
    if not args.no_center:  # fit centering mean over the (few) overfit clips
        hs = (torch.load(c, map_location="cpu", weights_only=False)["hidden"] for c in caches)
        n_caches, _ = connector.fit_feature_mean(hs)
        logger.info("fitted feature_mean over %d clips", n_caches)
    inject = (
        [int(x) for x in args.inject_layers.split(",")]
        if args.inject_layers
        else default_inject_layers(len(pipe.dit.blocks))
    )
    # Probe harness = authoritative source for the hard gate metrics (we own the
    # loop, so grad norms are exact — unlike under DeepSpeed). every=1: every step.
    from think_gen.instrumentation import ConditioningMonitor

    monitor = ConditioningMonitor(args.work, every=1, util_every=10)
    patch_wan_pipeline(pipe, connector, inject_layers=inject, monitor=monitor)
    for i in pipe.vlm_inject_layers:  # move freshly-added branch params to device/dtype
        pipe.dit.blocks[i].cross_attn.to(dev, dt)
    # S2 Fix A: attach anchor losses (BEFORE set_vlm_conditioning_trainable so its
    # "vlm_conditioner." name match makes the head params trainable).
    anchor = None
    if args.anchor:
        from think_gen.anchor_losses import AnchorLosses

        anchor = AnchorLosses(d_dit=pipe.dit.dim, d_vlm=d_vlm, warmup_steps=args.anchor_warmup).to(
            dev
        )
        pipe.vlm_conditioner.anchor = anchor
        logger.info("anchor losses enabled (warmup=%d)", args.anchor_warmup)
    trainable = set_vlm_conditioning_trainable(module)
    # Image-null seam (parse_extra_inputs override): needed by the condition-dropout
    # table; harmless otherwise (only acts on _drop_image).
    from think_gen.train_support import install_image_dropout, wrap_forward_with_aux

    install_image_dropout(module, monitor=monitor)
    # Forward-wrap: aux loss (if anchor) + zero keep-alive over the VLM-side trainable
    # params. Keep-alive is mandatory when cond_dropout can null the plan: a plan-null
    # bridge sample bypasses the connector, so the loss would depend on no trainable
    # param -> requires_grad=False -> backward() crashes. Mirrors the real run so this
    # harness validates the exact deploy path.
    if args.cond_dropout or args.anchor:
        keepalive = [p for p in module.parameters() if p.requires_grad]
        wrap_forward_with_aux(
            module,
            pipe.vlm_conditioner if args.anchor else None,
            keepalive_params=keepalive,
        )
    n_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    logger.info("Inject %s; %d trainable tensors, %.1fM", inject, len(trainable), n_params / 1e6)

    # --- build a tiny metadata.csv (video, prompt, vlm_feature) from the caches ---
    os.makedirs(args.work, exist_ok=True)
    meta = os.path.join(args.work, "overfit_metadata.csv")
    rows = []
    for c in caches:
        rec = torch.load(c, map_location="cpu", weights_only=False)
        rows.append(
            {
                "video": rec["video"],
                "prompt": rec["prompt"],
                "vlm_feature": os.path.relpath(c, args.base_path),
            }
        )
    with open(meta, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "prompt", "vlm_feature"])
        w.writeheader()
        w.writerows(rows)
    logger.info("Wrote %d-row metadata: %s", len(rows), meta)

    def load_feat(rel: str):  # keep only the tensors the connector needs
        t = torch.load(os.path.join(args.base_path, rel), map_location="cpu", weights_only=False)
        feat = {"hidden": t["hidden"], "token_region": t["token_region"]}
        if t.get("stage_mask") is not None:  # v2 two-stage cache (omit None for v1)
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
    if args.cond_dropout:  # exercise the S2 §2 table on the overfit clips
        from think_gen.train_support import CondDropoutDataset

        dataset = CondDropoutDataset(dataset)
        logger.info("condition-dropout table enabled for overfit")

    # --- overfit loop ---
    opt = torch.optim.AdamW((p for p in module.parameters() if p.requires_grad), lr=args.lr)
    module.train()
    scale0 = pipe.dit.blocks[inject[0]].cross_attn.scale
    losses = []
    branches = [pipe.dit.blocks[i].cross_attn for i in inject]
    if args.disable_vlm:  # NO-VLM control: force the branch inert (keep the kwarg so
        pipe.vlm_conditioner.disabled = True  # DiffSynth's parse_extra_inputs still finds it)
    for step in range(args.steps):
        data = dataset[step % len(dataset)]
        if args.fixed_timestep:  # identical t + noise every step → comparable loss
            torch.manual_seed(1234 + (step % len(dataset)))
            torch.cuda.manual_seed_all(1234 + (step % len(dataset)))
        loss = module.forward(data)
        if step == 0 and args.anchor and not args.disable_vlm:  # grad-ckpt attach-point check
            assert pipe.vlm_conditioner._anchor_step > 0, (
                "anchor active but no aux loss was computed at step 0 — the connector "
                "output did not require grad (grad-checkpointing attach-point failure)"
            )
            logger.info("anchor aux backprops (step-0 assert passed): last=%s", anchor.last)
        opt.zero_grad()
        loss.backward()
        monitor.record_grad_groups(connector, branches)  # exact: we own the loop
        opt.step()
        losses.append(float(loss.item()))
        if step % 5 == 0:
            logger.info(
                "[%s] step %3d  loss %.4f  |scale0|=%.4f  dose=%s  aux=%s",
                args.tag,
                step,
                losses[-1],
                float(scale0.detach().abs().mean()),
                monitor._branch.get(inject[0], {}).get("dose_ratio"),
                anchor.last.get("total") if args.anchor else None,
            )
        monitor.tick()

    first = sum(losses[:5]) / min(5, len(losses))
    last = sum(losses[-5:]) / min(5, len(losses))
    drop = 100 * (1 - last / max(1e-9, first))
    logger.info(
        "=== OVERFIT DONE [%s]: first5=%.4f last5=%.4f drop=%.1f%% |scale0|=%.4f ===",
        args.tag,
        first,
        last,
        drop,
        float(scale0.detach().abs().mean()),
    )


if __name__ == "__main__":
    main()
