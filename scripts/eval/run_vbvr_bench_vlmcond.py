"""Generate VBVR-Bench videos with the VLM-CONDITIONED TI2V-5B (eval-in-the-loop).

The conditioned model needs the frozen VLM at INFERENCE, not just training. This
mirrors ``run_vbvr_bench.py`` exactly for the generation settings (resolution,
frame count, negative prompt, seed, fps → the score stays leaderboard-comparable
and directly comparable to the baseline 0.5636) but adds the conditioning path:

    base TI2V-5B pipe  →  patch_wan_pipeline (rebuild gated branches + connector)
                       →  load the conditioned checkpoint (strict=False)
    per clip:  first_frame + prompt → Qwen3-VL think trace → tapped features
               → prime_inference_features → pipe(...) → save

Train/eval feature parity: we reuse the extractor's ``load_models`` / ``extract_one``
with the SAME defaults the 100k extraction used (Qwen3-VL-8B-Thinking, planning
prompt, multi_with_final tap incl. final layer, 8 layers, two-stage prefill@16 +
postgen@768 → stage_mask), and read the connector dims (n_tap, d_vlm, num_latents)
+ injected block indices FROM the checkpoint so they can't drift. (Open refinement:
eval uses HF free-gen; training forced </think> at a 512 thinking-budget via vLLM.)

Output layout + scoring are identical to the baseline:
    <out>/<split_folder>/<task>/<idx:05d>.mp4
    python run_evaluation.py --model_path <out> --gt_base <gt_base>   # VBVR-EvalKit

Multi-GPU: one process per GPU with ``--num-shards N --shard i``. Each process
loads BOTH the VLM (~10 GB) and the WAN pipe; use ``--offload`` on <80 GB GPUs.

CFG modes (--plan-cfg; decision memo "multi-condition CFG for text T + plan P"):

* ``nested`` (default) — Form A, IP2P-nested, plan innermost; the image condition
  I rides un-guided in all passes (it lives in DiffSynth's ``inputs_shared``):

      v̂ = v(neg,I,∅P) + s_T·[v(T,I,∅P) − v(neg,I,∅P)] + s_P·[v(T,I,P) − v(T,I,∅P)]

  Three sequential forwards per denoising step; the plan appears ONLY in the
  third — the negative-prompt pass is never contaminated, and the plan-free
  passes use the branch's exact bypass (tokens=None), not a zeroed embedding.
  s_T = ``--cfg-scale`` (default 5.0, DiffSynth's Wan default → baseline
  comparability); s_P = ``--plan-cfg-scale`` (default 1.5; sweep {1.0,1.5,2.0}).
  Semantics of s_P: **0 = exact baseline text-CFG** (plan absent from every
  pass, 2 forwards/step, bit-identical guidance to the unconditioned protocol
  under the same weights); **1 = include the plan un-amplified** (≠ off);
  **>1 amplifies the plan's marginal direction given T and I**.
  Implemented by composition (think_gen.plan_cfg.NestedPlanCFG returns
  ``v_text + (s_P/s_T)·(v_plan − v_text)`` to DiffSynth's posi slot, whose own
  merge then reproduces v̂); the pipeline's CFG structure is verified against
  byte-exact ``a205acb`` anchors at startup and drift aborts the run loudly.

* ``legacy`` — the pre-memo protocol behind ALL existing VBVR numbers: the
  conditioning tokens persist across the denoising loop and (via the [1→batch]
  broadcast) appear in BOTH the conditional and unconditional CFG passes, so
  the plan direction cancels in the CFG delta and enters only through the
  un-amplified base term (the documented deficiency). ``--plan-cfg-scale`` is
  meaningless here and rejected if passed. Keep for A/B attribution.

feature_mean guard: after loading, ``connector.feature_mean`` all-zero means the
load-bearing mean-centering would silently no-op → hard exit. New checkpoints
(step-3000+ of the a1/a2 runs) carry it; for older ones pass
``--refit-feature-mean N`` to stream N caches from ``--vlm-cache-root``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # scripts/eval  -> run_vbvr_bench
sys.path.insert(0, os.path.join(_HERE, "..", "data"))  # scripts/data -> extract_vlm_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse args: baseline generation knobs + the conditioning/VLM knobs."""
    from run_vbvr_bench import NEGATIVE_PROMPT

    p = argparse.ArgumentParser(description=__doc__)
    # --- generation (mirror run_vbvr_bench.py) ---
    p.add_argument("--gt-base", required=True, help="VBVR-Bench root (the GT).")
    p.add_argument("--out", required=True, help="Output root for generated mp4s.")
    p.add_argument(
        "--model-dir",
        default="/outputs/models/Wan2.2-TI2V-5B",
        help="HF-prefetched TI2V-5B weights (base DiT shards, T5, VAE, tokenizer).",
    )
    p.add_argument(
        "--ckpt",
        required=True,
        help="Conditioned checkpoint (.safetensors) from train_vlm_cond.py "
        "(LoRA or full-FT; DiT-side blocks.* + pipe.vlm_conditioner.connector.*).",
    )
    p.add_argument(
        "--lora-alpha",
        type=float,
        default=1.0,
        help="LoRA merge strength for a LoRA ckpt (1.0 = as trained; ignored for full-FT).",
    )
    p.add_argument(
        "--vlm-cache-root",
        default="",
        help="If set, READ pre-extracted VLM features (.pt) from this dir (keyed by clip "
        "video path via cache_path_for) instead of running the VLM here — exact parity "
        "with the training extraction, and NO VLM is loaded at eval.",
    )
    p.add_argument("--height", type=int, default=0, help="DEVIATION: force gen height (0 = raw).")
    p.add_argument("--width", type=int, default=0, help="DEVIATION: force gen width (0 = raw).")
    p.add_argument(
        "--num-frames",
        type=int,
        default=0,
        help="DEVIATION: force frame count (0 = GT clip's raw count, like authors).",
    )
    p.add_argument(
        "--max-pixels",
        type=int,
        default=0,
        help="DEVIATION: cap native gen resolution (OOM escape; prefer --offload).",
    )
    p.add_argument(
        "--offload",
        action="store_true",
        help="DiffSynth model CPU-offload so VLM + native-res gen fit a smaller GPU.",
    )
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
    # --- plan-direction CFG (see module docstring for the exact semantics) ---
    p.add_argument(
        "--plan-cfg",
        choices=["nested", "legacy"],
        default="nested",
        help="nested (default): Form A plan-marginal guidance, plan ONLY in the third "
        "forward. legacy: plan rides in both CFG passes (the old protocol).",
    )
    p.add_argument(
        "--plan-cfg-scale",
        type=float,
        default=None,
        help="s_P for --plan-cfg nested (default 1.5; memo sweep {1.0,1.5,2.0}). "
        "0 = exact baseline text-CFG (plan fully off); 1 = include un-amplified. "
        "Rejected with --plan-cfg legacy (no separate plan scale exists there).",
    )
    p.add_argument(
        "--cfg-scale",
        type=float,
        default=5.0,
        help="s_T: DiffSynth text CFG scale (default 5.0 = the Wan TI2V default the "
        "baseline eval inherits; keep it for score comparability).",
    )
    p.add_argument(
        "--refit-feature-mean",
        type=int,
        default=0,
        help="Old-checkpoint fallback when connector.feature_mean is all-zero: stream "
        "this many caches from --vlm-cache-root (one in RAM at a time) and refit "
        "the mean before generating. 0 (default) = hard-exit instead (e.g. 256).",
    )
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="Cap total samples (0 = all).")
    p.add_argument(
        "--domain",
        choices=["all", "in", "out"],
        default="all",
        help="Filter clips by VBVR-Bench split before sharding: 'in'=In-Domain_50, "
        "'out'=Out-of-Domain_50, 'all'=both (default). Lets a pool cover one split "
        "(e.g. long OOD clips on A100, short ID clips on A6000).",
    )
    # --- VLM extraction (MUST match training; defaults = the extraction defaults) ---
    p.add_argument("--vlm-model-id", default="Qwen/Qwen3-VL-8B-Thinking")
    p.add_argument("--vlm-dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--prompt-variant", default="planning")
    p.add_argument("--tap-policy", default="multi_with_final")
    p.add_argument("--tap-count", type=int, default=8)
    p.add_argument("--max-think-tokens", type=int, default=256)  # only used with --single-stage
    p.add_argument("--max-new-tokens", type=int, default=3072)
    # v2 two-stage cache (match training): prefill stub + post-gen window + stage_mask.
    p.add_argument(
        "--single-stage",
        dest="two_stage",
        action="store_false",
        help="Disable v2 two-stage extraction (legacy single-tensor features).",
    )
    p.set_defaults(two_stage=True)
    p.add_argument("--prefill-tokens", type=int, default=16)
    p.add_argument("--postgen-tokens", type=int, default=768)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    return p.parse_args()


def _vlm_args(args: argparse.Namespace) -> argparse.Namespace:
    """Build the namespace shape that load_models/extract_one expect."""
    return argparse.Namespace(
        model_id=args.vlm_model_id,
        dtype=args.vlm_dtype,
        device="cuda",
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        pool="none",  # keep per-token states (training used none)
        max_think_tokens=args.max_think_tokens,
        two_stage=args.two_stage,  # v2: emit prefill + post-gen views + stage_mask
        prefill_tokens=args.prefill_tokens,
        postgen_tokens=args.postgen_tokens,
        save_think_text=False,
    )


def load_conditioned(
    pipe,
    ckpt_path: str,
    device: str,
    dtype,
    lora_alpha: float = 1.0,
    refit_feature_mean: int = 0,
    vlm_cache_root: str = "",
) -> None:
    """Rebuild the conditioned model for inference — supports LoRA and full-FT ckpts.

    The checkpoint stores DiT-side params RELATIVE to ``pipe.dit`` (the save strips the
    ``pipe.dit.`` prefix) — e.g. ``blocks.N.cross_attn.{orig.k.lora_A...,k_vlm,gate}`` —
    and the connector under ``pipe.vlm_conditioner.*``. Connector dims + injected
    blocks are read from the ckpt so they can't drift from training.

    LoRA ckpts (``--vlm_train_mode lora``): the adapter keys reference the POST-patch
    module names (``cross_attn.orig.*``), so we patch first, then fuse the adapter
    sub-dict via DiffSynth ``pipe.load_lora`` (the exact mechanism the baseline LoRA
    eval uses), then load the gated branches. Full-FT ckpts: the whole trainable DiT
    loads directly. ``lora_alpha`` is the inference merge strength (1.0 = as trained).

    feature_mean guard: an all-zero ``connector.feature_mean`` after loading means
    the load-bearing mean-centering (docs/vlm-conditioning-rca.md §1.5) would be a
    silent no-op — the connector would run on collapsed features. That hard-exits
    unless ``refit_feature_mean > 0``, which streams that many caches from
    ``vlm_cache_root`` (one in RAM at a time) and refits the mean here.
    """
    import os
    import tempfile
    from pathlib import Path

    from safetensors.torch import load_file, save_file

    from think_gen.connector import VLMWanConnector, iter_cache_hidden
    from think_gen.wan_patch import patch_wan_pipeline

    sd = load_file(ckpt_path)
    pw_key = "pipe.vlm_conditioner.connector.proj_w"
    if pw_key not in sd:
        raise SystemExit(f"{ckpt_path}: missing {pw_key} (not a conditioned checkpoint?)")
    n_tap, d_vlm, d_dit = sd[pw_key].shape
    num_latents = sd["pipe.vlm_conditioner.connector.latents"].shape[0]

    # DiT-side keys (LoRA adapters + gated branches) are stored as "blocks.N..."
    # (relative to pipe.dit); connector keys keep the "pipe.vlm_conditioner." prefix.
    dit_sd = {k: v for k, v in sd.items() if not k.startswith("pipe.vlm_conditioner.")}
    cond_sd = {
        k[len("pipe.vlm_conditioner.") :]: v
        for k, v in sd.items()
        if k.startswith("pipe.vlm_conditioner.")
    }
    is_lora = any(".lora_A." in k or ".lora_B." in k for k in dit_sd)
    inject = sorted(
        {
            int(k.split(".")[1])
            for k in dit_sd
            if k.startswith("blocks.") and ".cross_attn.k_vlm." in k
        }
    )
    if not inject:
        raise SystemExit(f"{ckpt_path}: no gated-branch (cross_attn.k_vlm) keys found")

    connector = VLMWanConnector(
        d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=d_dit, num_latents=num_latents
    ).to(device, dtype)
    patch_wan_pipeline(pipe, connector, inject_layers=inject)  # cross_attn -> orig + branches
    for i in pipe.vlm_inject_layers:  # branch params start on CPU/fp32
        pipe.dit.blocks[i].cross_attn.to(device, dtype)

    if is_lora:
        # Fuse the LoRA adapters onto the post-patch DiT (keys reference cross_attn.orig.*
        # and self_attn.* — both exist now). Same fuse path as the baseline LoRA eval.
        lora_sd = {k: v for k, v in dit_sd.items() if ".lora_A." in k or ".lora_B." in k}
        with tempfile.TemporaryDirectory() as td:
            lp = os.path.join(td, "adapter.safetensors")
            save_file(lora_sd, lp)
            pipe.load_lora(pipe.dit, lp, alpha=lora_alpha)
        rest = {k: v for k, v in dit_sd.items() if ".lora_A." not in k and ".lora_B." not in k}
    else:
        rest = dit_sd  # full-FT: the entire trainable DiT

    md = pipe.dit.load_state_dict(rest, strict=False)  # gated branches (+ full DiT if full-FT)
    mc = pipe.vlm_conditioner.load_state_dict(cond_sd, strict=False)
    # feature_mean may legitimately be absent from OLD checkpoints (pre-mean-centering);
    # it is handled by the all-zero guard below, not the missing-keys hard-fail.
    missing = [k for k in mc.missing_keys if k != "connector.feature_mean"]
    if missing:
        raise SystemExit(f"connector keys missing from ckpt: {missing[:5]} ...")

    # --- feature_mean guard: centering must not silently no-op ------------------
    feature_mean = pipe.vlm_conditioner.connector.get_buffer("feature_mean")
    if not bool((feature_mean != 0).any()):
        if refit_feature_mean > 0:
            if not vlm_cache_root:
                raise SystemExit(
                    "--refit-feature-mean requires --vlm-cache-root (the training "
                    "extraction cache dir, e.g. /outputs/vbvr/vlm_cache)."
                )
            logger.info(
                "feature_mean is all-zero: refitting from %d caches under %s (streaming)",
                refit_feature_mean,
                vlm_cache_root,
            )
            n_caches, n_tokens = connector.fit_feature_mean(
                iter_cache_hidden(Path(vlm_cache_root), refit_feature_mean)
            )
            if n_caches == 0:
                raise SystemExit(f"--refit-feature-mean: no .pt caches under {vlm_cache_root}")
            logger.info("feature_mean refit from %d caches (%d tokens)", n_caches, n_tokens)
        else:
            raise SystemExit(
                f"{ckpt_path}: connector.feature_mean is ALL-ZERO after loading — the "
                "checkpoint predates the mean-centering fit (or was saved unfitted), so "
                "the load-bearing centering would silently no-op and the conditioning "
                "would run on collapsed features. Fix: use a checkpoint that carries "
                "pipe.vlm_conditioner.connector.feature_mean (step-3000+ of the a1/a2 "
                "runs), or pass --refit-feature-mean 256 together with --vlm-cache-root "
                "to refit it here from the training caches."
            )
    # the gated branches MUST have landed — else the gate stays zero-init and the model
    # silently degrades to base behavior.
    bad = [
        k for k in md.unexpected_keys if "cross_attn.k_vlm" in k or k.endswith("cross_attn.gate")
    ]
    if bad:
        raise SystemExit(f"gated-branch keys not applied (unexpected): {bad[:5]} ...")
    logger.info(
        "conditioned ckpt loaded: lora=%s alpha=%.2f inject=%s n_tap=%d d_vlm=%d d_dit=%d N=%d | "
        "dit-side loaded=%d (unexpected=%d) connector unexpected=%d",
        is_lora,
        lora_alpha,
        inject,
        n_tap,
        d_vlm,
        d_dit,
        num_latents,
        len(rest) - len(md.unexpected_keys),
        len(md.unexpected_keys),
        len(mc.unexpected_keys),
    )


def main() -> None:
    """Generate VBVR-Bench videos for this shard with the conditioned model."""
    from pathlib import Path

    import torch
    from diffsynth.utils.data import save_video
    from extract_vlm_features import extract_one, load_models
    from PIL import Image, ImageOps
    from run_vbvr_bench import build_pipeline, capped_size, gt_num_frames, list_samples

    from think_gen.conditioning import PromptVariant, TapConfig, TapPolicy, cache_path_for
    from think_gen.plan_cfg import (
        PLAN_CFG_SCALE_DEFAULT,
        NestedPlanCFG,
        PlanCFGDriftError,
        PlanSwitch,
        verify_cfg_seam,
    )
    from think_gen.wan_patch import prime_inference_features

    args = parse_args()
    out_root = Path(args.out)
    gt_base = Path(args.gt_base)

    # Resolve the plan-CFG mode up front (fail fast on a contradictory request).
    if args.plan_cfg == "legacy":
        if args.plan_cfg_scale is not None:
            raise SystemExit(
                "--plan-cfg-scale only applies to --plan-cfg nested: legacy mode puts "
                "the plan in both CFG passes with no separate plan scale."
            )
        plan_scale = None
    else:
        plan_scale = PLAN_CFG_SCALE_DEFAULT if args.plan_cfg_scale is None else args.plan_cfg_scale

    samples = list_samples(gt_base)
    if args.domain == "in":
        samples = [s for s in samples if s[0] == "In-Domain_50"]
    elif args.domain == "out":
        samples = [s for s in samples if s[0] == "Out-of-Domain_50"]
    if args.limit:
        samples = samples[: args.limit]
    shard = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard]
    logger.info(
        "shard %d/%d: %d of %d samples; ckpt=%s; offload=%s; plan_cfg=%s (s_T=%.3g s_P=%s)",
        args.shard,
        args.num_shards,
        len(shard),
        len(samples),
        args.ckpt,
        args.offload,
        args.plan_cfg,
        args.cfg_scale,
        "n/a" if plan_scale is None else f"{plan_scale:.3g}",
    )

    # Conditioning features: either PRE-EXTRACTED (--vlm-cache-root; same vLLM v2
    # pipeline as training → exact parity + no per-clip VLM at eval) or extracted
    # on-the-fly with the frozen VLM (HF). Cache mode skips loading the VLM entirely.
    use_cache = bool(args.vlm_cache_root)
    cache_root = Path(args.vlm_cache_root) if use_cache else None
    cfg = TapConfig(
        model_id=args.vlm_model_id,
        prompt_variant=PromptVariant(args.prompt_variant),
        policy=TapPolicy(args.tap_policy),
        layer_count=args.tap_count,
        max_think_tokens=args.max_think_tokens,
        dtype=args.vlm_dtype,
    )
    if use_cache:
        logger.info("VLM features: reading pre-extracted cache at %s (no VLM loaded)", cache_root)
        vlm = None
    else:
        vlm = load_models(_vlm_args(args), cfg)
    pipe = build_pipeline(args.model_dir, dit_path="", offload=args.offload)
    load_conditioned(
        pipe,
        args.ckpt,
        device="cuda",
        dtype=torch.bfloat16,
        lora_alpha=args.lora_alpha,
        refit_feature_mean=args.refit_feature_mean,
        vlm_cache_root=args.vlm_cache_root,
    )

    router = plan_switch = None
    if args.plan_cfg == "nested":
        import inspect

        # Exact-anchor check of DiffSynth's CFG structure (sequential posi→nega +
        # merge, cfg_merge=False default). A drifted/unpinned DiffSynth aborts HERE,
        # before any video is generated with silently wrong guidance.
        verify_cfg_seam(inspect.getsource(type(pipe).__call__))
        # Kill the silent [1→batch] broadcast: any batched pass that still sees plan
        # tokens (e.g. cfg_merge) now fails loudly instead of leaking the plan into
        # the uncond row. Plan-free passes are unaffected (tokens=None bypass).
        for i in pipe.vlm_inject_layers:
            pipe.dit.blocks[i].cross_attn.allow_broadcast = False
        plan_switch = PlanSwitch(pipe.vlm_conditioner.branches)
        router = NestedPlanCFG(
            pipe._orig_model_fn,
            plan_switch,
            text_cfg_scale=args.cfg_scale,
            plan_cfg_scale=plan_scale,
        )

    done = failed = 0
    for folder, task, idx in shard:
        out_mp4 = out_root / folder / task / f"{int(idx):05d}.mp4"
        if out_mp4.exists():
            continue
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        sdir = gt_base / folder / task / idx
        try:
            prompt = (sdir / "prompt.txt").read_text().strip()
            raw_image = Image.open(sdir / "first_frame.png").convert("RGB")
            # Conditioning features: pre-extracted cache (parity with training) or on-the-fly VLM.
            if use_cache:
                cpath = cache_path_for(cache_root, f"{folder}/{task}/{idx}/ground_truth.mp4")
                if not cpath.exists():
                    raise FileNotFoundError(f"no cached VLM feature at {cpath}")
                rec = torch.load(cpath, map_location="cpu", weights_only=False)
            else:
                with torch.inference_mode():
                    rec = extract_one(vlm, raw_image, prompt, cfg.prompt_variant, _vlm_args(args))
            # Generation image: raw (authors' exact path) or a deviation resize.
            if args.width and args.height:
                gen_image = ImageOps.fit(raw_image, (args.width, args.height), centering=(0.5, 0.5))
            elif args.max_pixels:
                tw, th = capped_size(raw_image.width, raw_image.height, args.max_pixels)
                gen_image = ImageOps.fit(raw_image, (tw, th), centering=(0.5, 0.5))
            else:
                gen_image = raw_image
            num_frames = args.num_frames or gt_num_frames(sdir / "ground_truth.mp4")
            with torch.inference_mode():
                # Computes the clip's tokens (stashed on the branches) and restores
                # pipe.model_fn = pipe._orig_model_fn (legacy: tokens then persist
                # across BOTH CFG passes for the whole denoising loop).
                tokens = prime_inference_features(
                    pipe, rec["hidden"], rec["token_region"], rec.get("stage_mask")
                )
                if router is not None:
                    # Nested: start every pass plan-free; the router turns the plan
                    # on ONLY for the third (plan-marginal) forward of each step.
                    plan_switch.tokens = tokens
                    plan_switch(False)
                    router.reset()
                    pipe.model_fn = router
                video = pipe(
                    prompt=prompt,
                    negative_prompt=args.negative_prompt,
                    input_image=gen_image,
                    height=gen_image.height,
                    width=gen_image.width,
                    num_frames=num_frames,
                    seed=args.seed,
                    tiled=True,
                    cfg_scale=args.cfg_scale,
                )
            save_video(video, str(out_mp4), fps=args.fps, quality=5)
            done += 1
        except PlanCFGDriftError:
            # Structural drift means EVERY sample's guidance would be wrong — abort
            # the shard loudly instead of skip-and-continue.
            raise
        except Exception as exc:  # noqa: BLE001 - one bad sample must not kill the shard
            failed += 1
            logger.warning("FAILED %s/%s/%s (%s); skipping", folder, task, idx, exc)
            torch.cuda.empty_cache()
            continue
        if done % 10 == 0:
            logger.info("shard %d: %d/%d generated", args.shard, done, len(shard))
    logger.info("shard %d DONE: %d generated, %d failed -> %s", args.shard, done, failed, out_root)


if __name__ == "__main__":
    main()
