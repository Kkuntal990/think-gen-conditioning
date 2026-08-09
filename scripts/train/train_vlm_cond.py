"""Conditioned SFT: VLM-conditioned Wan2.2-TI2V-5B fine-tune (the real run).

Clones the baseline full fine-tune recipe (same DiffSynth ``train.py`` /
``runner.py`` accelerate+DeepSpeed loop, clean-resume patched, same lr / steps /
data) and adds ONLY the VLM conditioning path, so a comparison to the 0.5636
baseline isolates the effect of the conditioning. The validated overfit harness
(``overfit_vlm_cond.py``) proved the path learns; this scales it to a real,
checkpointed, multi-GPU run by reusing DiffSynth's own training machinery
instead of a hand-rolled loop.

It imports DiffSynth's ``train.py`` as a module (the ``__main__`` guard means the
stock script body does NOT run), reconstructs the same ``UnifiedDataset`` +
``WanTrainingModule`` + ``ModelLogger`` + ``launch_training_task`` it would, and
injects three things:

1. a ``vlm_feature`` dataset operator that loads our ``.pt`` caches (the stock
   ``special_operator_map`` has no entry for it; ``parse_extra_inputs`` then
   passes the loaded dict straight through to ``model_fn`` kwargs);
2. the gated VLM cross-attn branches + connector via ``patch_wan_pipeline``;
3. overrides of ``trainable_modules()`` (the runner builds the optimizer from it)
   and ``export_trainable_state_dict()`` (ModelLogger saves from it) so BOTH the
   connector (added at ``pipe.vlm_conditioner.*``, after DiffSynth's own
   trainable-tracking ran) and the new branch params are optimized AND saved.

Trainable surface:
* ``--vlm_train_mode full`` (default): the full DiT (exactly as the baseline,
  ``--trainable_models dit``) PLUS the connector + gated branches. Matched to the
  baseline except for the conditioning → clean A/B.
* ``--vlm_train_mode bridge``: freeze the DiT, train only connector + branches
  (cheap ablation: "can a frozen WAN be steered by VLM features?").
* ``--vlm_train_mode lora``: LoRA adapters on the DiT (passed via ``--lora_base_model
  dit --lora_target_modules q,k,v,o,ffn.0,ffn.2 --lora_rank N``; base frozen) PLUS the
  connector + gated branches. Matched to the LoRA baseline (0.5704) + conditioning.

Checkpoints keep FULL key names (no ``--remove_prefix_in_ckpt``) because the
patch renames the injected blocks' cross-attn to ``cross_attn.orig.*`` and adds
``cross_attn.{k_vlm,v_vlm,norm_k_vlm,gate}`` + ``vlm_conditioner.connector.*``;
the conditioned-eval loader rebuilds that exact structure (base pipe →
``patch_wan_pipeline`` → ``load_state_dict(strict=False)``) and runs the VLM in
the loop. The clean-resume patch's versioned ``accelerate_checkpoints/step-N``
directories separately hold trainable model, optimizer, scheduler, and per-rank RNG
state for preemption resume.

Launch exactly like the baseline (accelerate + the same DeepSpeed config):
    accelerate launch --num_processes 4 --config_file <zero2.yaml> \\
        scripts/train/train_vlm_cond.py \\
        --ds_dir /workspace/DiffSynth-Studio \\
        --dataset_base_path /localdata/vbvr \\
        --vlm_cache_base /outputs/vbvr \\
        --dataset_metadata_path /outputs/vbvr/Wan2.2-TI2V-5B/metadata_vlm.csv \\
        --data_file_keys video,vlm_feature \\
        --extra_inputs input_image,vlm_feature \\
        --height 384 --width 384 --num_frames 209 --dataset_repeat 1 \\
        --dataset_num_workers 8 --gradient_accumulation_steps 1 \\
        --model_paths "<json>" --tokenizer_path <path> \\
        --learning_rate 1e-5 --num_epochs 1 --save_steps 2000 \\
        --trainable_models dit --find_unused_parameters \\
        --output_path /outputs/checkpoints/wan22-ti2v5b-vbvr-100k-vlmcond
"""

from __future__ import annotations

import argparse
import csv
import datetime
import functools
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _read_first_vlm_feature(metadata_path: str) -> str:
    """Return the ``vlm_feature`` value of the first metadata row (to infer dims)."""
    with open(metadata_path, newline="") as f:
        row = next(csv.DictReader(f))
    if "vlm_feature" not in row:
        raise SystemExit(
            f"metadata {metadata_path} has no 'vlm_feature' column "
            "(build it with scripts/data/build_vlm_metadata.py)"
        )
    return row["vlm_feature"]


def _load_vlm_feature(rel: str, vlm_base: str) -> dict:
    """Load one cached ``.pt`` for DiffSynth's ``special_operator_map``.

    MUST be a module-level function (bound to ``vlm_base`` via ``functools.partial``),
    not a local closure: the clean-resume patch runs the DataLoader with
    ``multiprocessing_context="spawn"``, which pickles the operator to ship it to
    workers — a local closure raises ``Can't pickle local object``. Passes the v2
    ``stage_mask`` through when present (a ``None`` would break DiffSynth's
    tensor-to-device pass over the feature dict; v1 caches omit it).
    """
    import torch

    rec = torch.load(os.path.join(vlm_base, rel), map_location="cpu", weights_only=False)
    feat = {"hidden": rec["hidden"], "token_region": rec["token_region"]}
    if rec.get("stage_mask") is not None:
        feat["stage_mask"] = rec["stage_mask"]
    return feat


def main() -> None:
    # Stage 1: find --ds_dir so we can import DiffSynth's train.py before building
    # the real parser (its arg definitions live in add_general/video_size_config).
    boot = argparse.ArgumentParser(add_help=False)
    boot.add_argument("--ds_dir", required=True)
    ds_dir = boot.parse_known_args()[0].ds_dir
    sys.path.insert(0, os.path.join(ds_dir, "examples/wanvideo/model_training"))

    import accelerate
    import torch
    import train as ds_train  # DiffSynth example module (import does not run __main__)

    from think_gen.conditioning import reasoning_token_mask
    from think_gen.connector import VLMWanConnector
    from think_gen.train_support import (
        COND_DROPOUT_TABLES,
        CondDropoutDataset,
        _infer_cell,
        build_param_groups,
        describe_cond_dropout_table,
        install_image_dropout,
        validate_cond_dropout_table,
        wrap_forward_with_aux,
    )
    from think_gen.wan_patch import (
        default_inject_layers,
        patch_wan_pipeline,
        set_vlm_conditioning_trainable,
    )

    # Stage 2: full parser = DiffSynth's wan_parser() + our VLM-conditioning args.
    parser = ds_train.wan_parser()
    parser.add_argument("--ds_dir", required=True, help="DiffSynth-Studio clone root.")
    parser.add_argument(
        "--vlm_cache_base",
        default=None,
        help="Base dir for resolving the vlm_feature .pt paths. Defaults to "
        "--dataset_base_path, but for the real run the caches live on cephfs "
        "(/outputs/vbvr) while videos are staged to node-local NVMe, so set it.",
    )
    parser.add_argument(
        "--vlm_num_latents", type=int, default=128, help="Connector output tokens N."
    )
    parser.add_argument(
        "--vlm_inject_layers", default="", help="Comma block indices; default first ~1/3."
    )
    parser.add_argument(
        "--vlm_train_mode",
        choices=["full", "bridge", "lora"],
        default="full",
        help="full = DiT + connector + branches (matched to full-FT baseline); "
        "bridge = freeze DiT, train only connector + branches; "
        "lora = LoRA adapters on the DiT (via --lora_*) + connector + branches "
        "(matched to the LoRA baseline).",
    )
    parser.add_argument(
        "--metrics_every",
        type=int,
        default=100,
        help="Cadence (steps) for the hard gate metrics (connector cosines, dose, "
        "scales) -> OUTPUT_PATH/conditioning_metrics.jsonl. 0 disables.",
    )
    parser.add_argument(
        "--metrics_util_every",
        type=int,
        default=500,
        help="Cadence for the null-plan utilization counterfactual (costs one extra "
        "no-grad model forward per sample).",
    )
    parser.add_argument(
        "--vlm_calib_regions",
        choices=("attended", "reasoning"),
        default="attended",
        help="Token population the centering mean is fitted over. `attended` (default, the "
        "historical behaviour) uses every cached column — ~62%% IMAGE tokens at native "
        "resolution. `reasoning` fits on reasoning columns only, so the subtracted constant "
        "is calibrated on the tokens that carry the plan. Independent of --reasoning_only, "
        "which also MASKS the resampler; this only changes the fit.",
    )
    parser.add_argument(
        "--vlm_calib_samples",
        type=int,
        default=1000,
        help="Caches sampled to fit the connector's per-dim centering mean "
        "(kills the Qwen massive-activation constant). 0 disables centering. "
        "Sharded across ranks and streamed one-at-a-time, so this scales neither "
        "peak RAM (one cache) nor, much, wall time (read is split num_processes ways).",
    )
    parser.add_argument(
        "--dist_timeout",
        type=int,
        default=7200,
        help="Default process-group init/collective timeout in seconds. Must exceed "
        "the DeepSpeed-init rendezvous under cephfs contention (ctrbt died there on "
        "the ~10min default) and the feature_mean all-reduce skew when ranks finish "
        "their calib shards at different times on uneven nodes.",
    )
    parser.add_argument(
        "--cond_dropout",
        action="store_true",
        help="Enable the condition-dropout table (S2 §2, the DEFAULT recipe): per-sample "
        "null text/image/plan across 8 cells incl. the plan-only forcing cell that is "
        "the only source of demand for the plan.",
    )
    parser.add_argument(
        "--cond_dropout_table",
        default="default",
        help="Named condition-dropout table (only used with --cond_dropout). "
        "'default' = the running-baseline recipe (byte-identical to today); "
        "'rv1' = the recalibrated reasoning-only table (marginals text/image/plan = "
        "0.65/0.65/0.70; plan-forcing cell 0.10). Pairs with --reasoning_only.",
    )
    parser.add_argument(
        "--reasoning_only",
        action="store_true",
        help="Mask the VLM features to the reasoning (THINK) tokens only: the connector "
        "attends solely to the plan's reasoning hidden states (dropping the image + "
        "instruction regions), and the calibration mean is fit over the SAME tokens. "
        "Default off = every token attended (byte-identical to today). Round-trips to "
        "eval via a registered buffer in the checkpoint.",
    )
    parser.add_argument(
        "--anchor",
        action="store_true",
        help="Enable the S2 Fix A anchor losses (align + dispersive-vs-queue + VICReg "
        "belt) on the connector output, upstream of the per-block gate.",
    )
    parser.add_argument("--anchor_warmup", type=int, default=1000)
    parser.add_argument("--anchor_lambda_align", type=float, default=0.5)
    parser.add_argument("--anchor_lambda_disp", type=float, default=0.5)
    parser.add_argument("--anchor_tau", type=float, default=1.0)
    parser.add_argument("--anchor_vicreg_gamma", type=float, default=1.0)
    parser.add_argument("--anchor_vicreg_weight", type=float, default=0.16)
    parser.add_argument("--anchor_queue", type=int, default=2048)
    parser.add_argument(
        "--fixed_scale",
        type=float,
        default=None,
        help="Freeze the per-block LayerScale gate at this constant (not trained) instead "
        "of learning it. Removes the gate as a mute pathway and pins the branch's effective "
        "learning rate; the branch still grows via out_vlm/v_vlm. E.g. 0.01 = the init value.",
    )
    parser.add_argument(
        "--anchor_disp_normalize",
        action="store_true",
        help="S2 fix A1: ℓ2-normalize pooled output + queue before the dispersive "
        "distance (angular repulsion), removing the norm-growth shortcut that pays for "
        "within-clip token collapse. A2 (disp off) = --anchor_lambda_disp 0.",
    )
    args = parser.parse_args()
    if args.task not in ("sft", "sft:train"):
        raise SystemExit(f"VLM-cond wrapper supports task=sft, got {args.task!r}")

    # Resolve + validate the condition-dropout table by name (fail loudly at launch on
    # a bad name/table, not silently mid-run). 'default' aliases the running-baseline
    # table object, so CondDropoutDataset(dataset, cond_dropout_table) is byte-identical
    # to the pre-flag CondDropoutDataset(dataset) call.
    if args.cond_dropout_table not in COND_DROPOUT_TABLES:
        raise SystemExit(
            f"--cond_dropout_table {args.cond_dropout_table!r} unknown; "
            f"valid names: {sorted(COND_DROPOUT_TABLES)}"
        )
    cond_dropout_table = COND_DROPOUT_TABLES[args.cond_dropout_table]
    validate_cond_dropout_table(cond_dropout_table)

    vlm_base = args.vlm_cache_base or args.dataset_base_path

    # --- Accelerator (DiffSynth train.py + a longer PG timeout) ---
    # Two collectives can run long: the DeepSpeed-init rendezvous (ctrbt died here on
    # the default ~10min store timeout under cephfs contention) and the feature_mean
    # all-reduce below (ranks finish their calib shards at different times on uneven
    # nodes). Both run on the default PG, so raise its timeout to absorb them.
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        # use_seedable_sampler=True is LOAD-BEARING for correct preemption resume.
        # The clean-resume patch skips already-seen batches with skip_first_batches,
        # which only lands on the right samples if the epoch shuffle is reproducible
        # across restarts. With the accelerate DEFAULT (False), the shuffle is drawn
        # from the global RNG at iterate-time — and bitexact load_state() RESTORES the
        # checkpoint's RNG, so the resumed epoch re-shuffles differently => the skip
        # lands on the WRONG batches (empirically: hundreds of samples re-trained and a
        # matching number never seen per resume, over a 1-epoch run). Seedable makes the
        # order a pure fn of (seed, epoch), independent of the restored RNG. See
        # scripts/train/train_vlm_cond.py resume path + tests/test_resume_mode.py.
        dataloader_config=accelerate.DataLoaderConfiguration(
            use_seedable_sampler=True,
            data_seed=int(
                os.environ.get("THINKGEN_DATA_SEED", os.environ.get("THINKGEN_SEED", "42"))
            ),
        ),
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(
                find_unused_parameters=args.find_unused_parameters
            ),
            accelerate.InitProcessGroupKwargs(
                timeout=datetime.timedelta(seconds=args.dist_timeout)
            ),
        ],
    )

    # --- Dataset: stock video operator + our vlm_feature .pt loader ---
    # Only vlm_feature needs a special operator; our VBVR metadata has no
    # animate_face_video/input_audio columns, so the stock entries are moot. The
    # loader is the module-level _load_vlm_feature bound via functools.partial (NOT a
    # local closure) so it pickles for the DataLoader's spawn workers (clean-resume
    # sets multiprocessing_context="spawn").
    dataset = ds_train.UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=ds_train.UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=4 if not args.framewise_decoding else 1,
            time_division_remainder=1 if not args.framewise_decoding else 0,
        ),
        special_operator_map={
            "vlm_feature": functools.partial(_load_vlm_feature, vlm_base=vlm_base)
        },
    )
    if args.cond_dropout:  # S2 §2 default recipe: the condition-dropout table
        dropout_seed = int(
            os.environ.get("THINKGEN_DATA_SEED", os.environ.get("THINKGEN_SEED", "42"))
        )
        dataset = CondDropoutDataset(dataset, cond_dropout_table, seed=dropout_seed)
        logger.info(
            "condition-dropout table enabled (S2 §2), name=%s seed=%d: deterministic "
            "per-sample text/image/plan nulling across 8 cells incl. the plan-only forcing cell",
            args.cond_dropout_table,
            dropout_seed,
        )

    # --- Model: identical WanTrainingModule construction ---
    model = ds_train.WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        task=args.task,
        device="cpu"
        if (args.initialize_model_on_cpu or args.enable_model_cpu_offload)
        else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
    )

    # --- Inject VLM conditioning ---
    pipe = model.pipe
    dev, dt = accelerator.device, pipe.torch_dtype
    sample = torch.load(
        os.path.join(vlm_base, _read_first_vlm_feature(args.dataset_metadata_path)),
        map_location="cpu",
        weights_only=False,
    )
    n_tap, _, d_vlm = sample["hidden"].shape
    two_stage = sample.get("stage_mask") is not None
    logger.info(
        "VLM cache: hidden=%s n_tap=%d d_vlm=%d two_stage(v2 stage_mask)=%s",
        tuple(sample["hidden"].shape),
        n_tap,
        d_vlm,
        two_stage,
    )
    connector = VLMWanConnector(
        d_vlm=d_vlm,
        n_tap_layers=n_tap,
        d_dit=pipe.dit.dim,
        num_latents=args.vlm_num_latents,
        reasoning_only=args.reasoning_only,
    ).to(dev, dt)

    # Fit the per-dim calibration mean (centering) over a sample of caches BEFORE
    # training. Saved in the checkpoint (registered buffer) so train/eval centering
    # stay consistent.
    #
    # ALL ranks fit cooperatively: each streams a disjoint shard of the calib set
    # and we all-reduce the partial (sum, token-count). This is the fix for the
    # PG-1 NCCL watchdog crash — a rank-0-only fit takes ~40 min while ranks 1..N
    # race ahead and block on the next collective, tripping the default 10-min
    # watchdog. Here every rank stays in the SAME all-reduce (on the default PG,
    # which carries the raised --dist_timeout), so none stalls the others; sharding
    # also makes the read ~num_processes faster. Streamed one cache at a time, so
    # peak RAM is a single cache (~117 MiB), not the whole shard.
    if args.metrics_every >= 0 and args.vlm_calib_samples > 0:
        import csv as _csv

        # feature_mean is load-bearing: it removes Qwen's "massive activations" before the
        # projection (without it the projected context collapses — between-clip cos ~0.96).
        # It is a deterministic function of the calib set, so we cache the fitted tensor
        # next to the checkpoint and, on any RESUME, LOAD it instead of re-running the
        # ~20-min cooperative streaming fit (preemption is routine on the opportunistic H100
        # lane). This is correct regardless of whether accelerate.load_state carries the
        # buffer: bitexact save uses exclude_frozen_parameters=True, so buffer restore is
        # NOT guaranteed — the cached .pt makes the resumed centering correct either way.
        _fm_cache = os.path.join(args.output_path, "feature_mean.pt")
        _fm_loaded = False
        if os.path.exists(_fm_cache):
            try:
                _fm = torch.load(_fm_cache, map_location="cpu", weights_only=True)
                if tuple(_fm.shape) == tuple(connector.feature_mean.shape):
                    connector.feature_mean.copy_(_fm.to(connector.feature_mean.dtype))
                    _fm_loaded = True
                    if accelerator.is_main_process:
                        logger.info(
                            "loaded cached feature_mean %s (shape=%s, |mean| per layer=%s) "
                            "-> SKIPPED the ~20-min refit on resume",
                            _fm_cache,
                            tuple(_fm.shape),
                            [
                                round(float(connector.feature_mean[i].abs().mean()), 3)
                                for i in range(n_tap)
                            ],
                        )
                elif accelerator.is_main_process:
                    logger.warning(
                        "cached feature_mean %s shape %s != %s; ignoring, refitting",
                        _fm_cache,
                        tuple(_fm.shape),
                        tuple(connector.feature_mean.shape),
                    )
            except Exception as _e:  # noqa: BLE001 — a corrupt/partial cache must not block; refit
                if accelerator.is_main_process:
                    logger.warning("failed to load cached feature_mean (%r); refitting", _e)

        if not _fm_loaded:
            rels = []
            with open(args.dataset_metadata_path, newline="") as f:
                for row in _csv.DictReader(f):
                    rels.append(row["vlm_feature"])
                    if len(rels) >= args.vlm_calib_samples:
                        break
            # Strided shard so each rank gets an even spread across the (ordered) set.
            shard = rels[accelerator.process_index :: accelerator.num_processes]

            # Which token population the centering mean is fitted over. `attended` (the
            # historical behaviour) averages every cached column, which at native 1024^2 is
            # ~62% IMAGE tokens — so the subtracted "massive activation" constant is largely
            # image statistics even though it is then applied to reasoning columns too. On a
            # 32B cache (T~2100) that imbalance is larger than it was at 8B, and feature_mean
            # is load-bearing (docs/vlm-conditioning-rca.md), so `reasoning` makes it fittable
            # on the reasoning columns alone without turning on --reasoning_only masking.
            calib_reasoning = args.vlm_calib_regions == "reasoning" or args.reasoning_only

            def _stream_shard():
                for r in shard:
                    rec = torch.load(
                        os.path.join(vlm_base, r), map_location="cpu", weights_only=False
                    )
                    h = rec["hidden"]  # [L, T, d_vlm]
                    if calib_reasoning:
                        # Fit centering over the SAME tokens the connector attends: SELECT
                        # (not zero) the reasoning columns so partial_feature_sum's
                        # n_tokens (h.shape[1]) counts only kept tokens → correct mean.
                        keep = reasoning_token_mask(rec["token_region"])  # [T] bool
                        h = h[:, keep, :]
                    yield h

            total, n_tokens, n_caches = connector.partial_feature_sum(_stream_shard())
            if accelerator.num_processes > 1:
                import torch.distributed as dist

                # Pack [sum.flatten(), n_tokens] into one fp64 tensor for a single
                # all-reduce on the default PG (raised timeout absorbs node skew).
                packed = torch.cat([total.reshape(-1), total.new_tensor([float(n_tokens)])]).to(
                    accelerator.device
                )
                dist.all_reduce(packed, op=dist.ReduceOp.SUM)
                total = packed[:-1].reshape(total.shape).cpu()
                n_tokens = int(packed[-1].item())
            connector.set_feature_mean_from_sum(total, n_tokens)
            # Persist the fit so any future RESUME skips it (tiny [n_tap, d_vlm] tensor;
            # main rank only — output_path may not exist yet on a cold start).
            if accelerator.is_main_process:
                os.makedirs(args.output_path, exist_ok=True)
                torch.save(connector.feature_mean.detach().cpu(), _fm_cache)
                logger.info(
                    "fitted feature_mean over %d caches (%d ranks x ~%d, %d tokens): "
                    "|mean| per layer = %s; cached -> %s",
                    len(rels),
                    accelerator.num_processes,
                    len(shard),
                    n_tokens,
                    [round(float(connector.feature_mean[i].abs().mean()), 3) for i in range(n_tap)],
                    _fm_cache,
                )
    inject = (
        [int(x) for x in args.vlm_inject_layers.split(",")]
        if args.vlm_inject_layers
        else default_inject_layers(len(pipe.dit.blocks))
    )
    # Hard gate metrics (owner-mandated before any long A100 run) — main rank only.
    monitor = None
    if args.metrics_every > 0 and accelerator.is_main_process:
        from think_gen.instrumentation import ConditioningMonitor

        monitor = ConditioningMonitor(
            args.output_path,
            every=args.metrics_every,
            util_every=args.metrics_util_every,
        )
    patch_wan_pipeline(pipe, connector, inject_layers=inject, monitor=monitor)
    for i in pipe.vlm_inject_layers:  # newly-added branch params start on CPU/fp32
        pipe.dit.blocks[i].cross_attn.to(dev, dt)

    # S2 Fix A: attach the anchor losses to the conditioner (registered submodule →
    # head params move with the pipe and are optimized/checkpointed). Kept fp32
    # (compute is fp32 internally). Runs on EVERY rank (ZeRO-2 replicates params).
    if args.anchor:
        from think_gen.anchor_losses import AnchorLosses

        anchor = AnchorLosses(
            d_dit=pipe.dit.dim,
            d_vlm=d_vlm,
            lambda_align=args.anchor_lambda_align,
            lambda_disp=args.anchor_lambda_disp,
            tau=args.anchor_tau,
            vicreg_gamma=args.anchor_vicreg_gamma,
            vicreg_weight=args.anchor_vicreg_weight,
            warmup_steps=args.anchor_warmup,
            queue_size=args.anchor_queue,
            normalize_disp=args.anchor_disp_normalize,
        ).to(dev)
        pipe.vlm_conditioner.anchor = anchor
        if accelerator.is_main_process:
            logger.info(
                "anchor losses enabled: align=%.2f disp=%.2f(warmup %d, queue %d, "
                "normalize=%s) vicreg=%.3f(gamma %.2f)",
                args.anchor_lambda_align,
                args.anchor_lambda_disp,
                args.anchor_warmup,
                args.anchor_queue,
                args.anchor_disp_normalize,
                args.anchor_vicreg_weight,
                args.anchor_vicreg_gamma,
            )

    if args.vlm_train_mode == "bridge":
        set_vlm_conditioning_trainable(model)  # freeze DiT; train connector + branches only
    elif args.vlm_train_mode == "lora":
        # WanTrainingModule already applied LoRA (DiT base frozen, adapters trainable).
        # The connector + gated branches were added AFTER and default to requires_grad
        # =True; set them explicitly. Do NOT touch cross_attn.orig.* — that keeps the
        # LoRA adapters trainable and the base frozen, exactly as WanTrainingModule left it.
        for p in connector.parameters():
            p.requires_grad_(True)
        for i in pipe.vlm_inject_layers:
            br = pipe.dit.blocks[i].cross_attn
            for m in (br.k_vlm, br.v_vlm, br.norm_k_vlm, br.out_vlm):
                for p in m.parameters():
                    p.requires_grad_(True)
            br.scale.requires_grad_(True)
    else:  # full
        for p in connector.parameters():  # DiT already trainable (trainable_models=dit)
            p.requires_grad_(True)

    # Optional: pin the per-block LayerScale gate to a constant (IP-Adapter-style fixed
    # injection strength) instead of learning it. Runs AFTER the trainable-mode setup so
    # it overrides the requires_grad_(True) set there. A frozen scale is then skipped by
    # build_param_groups / the optimizer and by the keepalive requires_grad filter; it is
    # still exported (export_trainable_state_dict keeps ".cross_attn.scale") so the eval
    # loader reconstructs the exact value.
    if args.fixed_scale is not None:
        for i in pipe.vlm_inject_layers:
            br = pipe.dit.blocks[i].cross_attn
            with torch.no_grad():
                br.scale.fill_(args.fixed_scale)
            br.scale.requires_grad_(False)
        if accelerator.is_main_process:
            logger.info("branch LayerScale FROZEN at %.5f (not trained)", args.fixed_scale)

    # Anchor head params are trainable in every mode (bridge already re-enabled them
    # by the "vlm_conditioner." name match; full/lora need it explicit).
    if args.anchor:
        for p in pipe.vlm_conditioner.anchor.parameters():
            p.requires_grad_(True)

    # Forward-wrap: add the anchor aux loss (if any) AND a zero keep-alive over the
    # VLM-side trainable params. The keep-alive is load-bearing for cond_dropout: on a
    # plan-null sample the connector is bypassed and no aux runs, so in bridge mode
    # (frozen DiT) the loss would depend on NO trainable param -> requires_grad=False
    # -> backward() crashes within the first steps (~25% of samples null the plan).
    # Installed AFTER the trainable-mode setup so it captures the final param set.
    # Runs for every arm whenever the plan can be dropped or an anchor is attached.
    if args.cond_dropout or args.anchor:
        keepalive = list(connector.parameters())
        for i in pipe.vlm_inject_layers:
            br = pipe.dit.blocks[i].cross_attn
            for m in (br.k_vlm, br.v_vlm, br.norm_k_vlm, br.out_vlm):
                keepalive += list(m.parameters())
            keepalive.append(br.scale)
        if args.anchor:
            keepalive += list(pipe.vlm_conditioner.anchor.parameters())
        wrap_forward_with_aux(
            model,
            pipe.vlm_conditioner if args.anchor else None,
            keepalive_params=keepalive,
        )

    # Image-null seam for the condition-dropout table: bind a parse_extra_inputs
    # override that omits input_image when _drop_image is set (in-distribution
    # pure-T2V for TI2V-5B). Also records the (T,I,P) cell.
    if args.cond_dropout:
        install_image_dropout(model, monitor=monitor)

    # Per-cell dose stratification (build C): tag every branch dose sample with the
    # (keep_text, keep_image, keep_plan) cell active in its forward, so the monitor can
    # emit dose_by_cell. ONLY wired under --cond_dropout (the only recipe where cells
    # vary) so a run without it never calls set_current_cell → dose_by_cell is omitted
    # and the metrics record stays byte-identical. Outermost forward wrap: set the cell
    # from the data dict before the inner forward (its model_fn records the dose), clear
    # to None after so no stale cell leaks into the suspended rescue/util forwards. The
    # grad-ckpt recompute + util counterfactual do not record tagged samples (record_
    # branch runs only while monitor._in_forward is True and the plan is present).
    if monitor is not None and args.cond_dropout:
        _cell_inner_forward = model.forward

        def _forward_with_cell(data, *a, **k):
            if isinstance(data, dict):
                try:
                    monitor.set_current_cell(_infer_cell(data))
                except Exception:  # pragma: no cover - stratification must never crash
                    monitor.set_current_cell(None)
            try:
                return _cell_inner_forward(data, *a, **k)
            finally:
                monitor.set_current_cell(None)

        model.forward = _forward_with_cell

    # Grad-norm capture without owning DiffSynth's runner loop (E0b path): hooks
    # accumulate per-group grad norms into the monitor, flushed on the next tick.
    # Exact under DDP/ZeRO-1 (unpartitioned grads); n/a under ZeRO-2.
    if monitor is not None:
        branches = [pipe.dit.blocks[i].cross_attn for i in pipe.vlm_inject_layers]
        monitor.register_grad_hooks(connector, branches)

    # The runner builds the optimizer from model.trainable_modules() and ModelLogger
    # saves from model.export_trainable_state_dict(); make BOTH live requires_grad
    # scans so the connector (registered after DiffSynth's trainable-tracking) and the
    # new branch params are optimized AND checkpointed. Keep full key names so the
    # eval loader can rebuild the patched structure.
    #
    # trainable_modules now returns AdamW PARAM GROUPS (list of dicts): the runner's
    # AdamW(model.trainable_modules(), lr, weight_decay=0.01) then excludes the
    # LayerScale scale, all norm gains, and biases from weight decay (S2 §0 hygiene —
    # wd is the only remaining force on the gate once the connector collapses).
    model.trainable_modules = lambda: build_param_groups(model)

    def export_trainable_state_dict(state_dict, remove_prefix=None):
        want = {n for n, p in model.named_parameters() if p.requires_grad}
        # feature_mean is a BUFFER, not a parameter, so the requires_grad filter drops
        # it — but it is load-bearing preprocessing (the massive-activation centering,
        # connector.py §feature_mean). The conditioned-eval loader rebuilds via
        # load_state_dict(strict=False), so a missing feature_mean silently defaults to
        # ZEROS = wrong inference (centering skipped). Keep it explicitly. (The anchor's
        # queue buffers are deliberately NOT kept — they rebuild fresh on restart.)
        # The connector's reasoning_only flag is a BUFFER (not a param) that the eval
        # loader restores via load_state_dict to reproduce the exact train-time masking,
        # so keep it too (self-describing checkpoint; missing → defaults to 0 = off).
        out = {
            k: v
            for k, v in state_dict.items()
            if k in want
            or k.endswith(".feature_mean")
            or k.endswith(".cross_attn.scale")
            or k.endswith(".reasoning_only")
        }
        if remove_prefix:
            out = {
                (k[len(remove_prefix) :] if k.startswith(remove_prefix) else k): v
                for k, v in out.items()
            }
        return out

    model.export_trainable_state_dict = export_trainable_state_dict

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if accelerator.is_main_process:
        logger.info(
            "VLM-cond ready: mode=%s inject=%s d_vlm=%d n_tap=%d N=%d dit.dim=%d blocks=%d | "
            "trainable=%.1fM",
            args.vlm_train_mode,
            inject,
            d_vlm,
            n_tap,
            args.vlm_num_latents,
            pipe.dit.dim,
            len(pipe.dit.blocks),
            n_train / 1e6,
        )

    # Durable run self-documentation: the resolved dropout table + the key S2 knobs.
    # Built on every rank (cheap dict; the wandb closure below reads it), logged +
    # persisted only on the main rank. cfg = the table describe (name/cells/marginals)
    # plus reasoning_only / train_mode / fixed_scale / disp mode.
    cfg = describe_cond_dropout_table(cond_dropout_table, args.cond_dropout_table)
    cfg["reasoning_only"] = bool(args.reasoning_only)
    cfg["train_mode"] = args.vlm_train_mode
    cfg["cond_dropout"] = bool(args.cond_dropout)
    if args.fixed_scale is not None:
        cfg["fixed_scale"] = args.fixed_scale
    if args.anchor:
        cfg["disp_mode"] = (
            "angular"
            if args.anchor_disp_normalize
            else "off"
            if args.anchor_lambda_disp == 0
            else "raw"
        )
    if accelerator.is_main_process:
        m = cfg["marginals"]
        logger.info(
            "run config: cond_dropout_table=%s (active=%s | marginals text=%.2f image=%.2f "
            "plan=%.2f) reasoning_only=%s train_mode=%s",
            args.cond_dropout_table,
            args.cond_dropout,
            m["text_present"],
            m["image_present"],
            m["plan_present"],
            args.reasoning_only,
            args.vlm_train_mode,
        )
        if monitor is not None:  # sink (b): durable in the metrics JSONL
            monitor.record_run_config(cfg)

    # --- Logger + launch (the clean-resume-patched runner) ---
    model_logger = ds_train.ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
    )
    # Sink (c): push the run config to the wandb run's config once, on the FIRST
    # on_step_end (wandb.init runs lazily inside the runner, so wandb.run is None here).
    # Nested over whatever on_step_end currently is (original OR the rescue-probe wrap)
    # so both fire; a logging failure must NEVER crash training (guarded try/except).
    if accelerator.is_main_process and args.enable_wandb_log:
        _prev_on_step_end = model_logger.on_step_end
        _wandb_cfg_pushed = {"done": False}

        def _on_step_end_wandb(acc, mdl, save_steps=None, **kwargs):
            _prev_on_step_end(acc, mdl, save_steps=save_steps, **kwargs)
            if not _wandb_cfg_pushed["done"]:
                _wandb_cfg_pushed["done"] = True
                try:
                    import wandb

                    if wandb.run is not None:
                        wandb.run.config.update(
                            {"cond_dropout": cfg, "reasoning_only": bool(args.reasoning_only)},
                            allow_val_change=True,
                        )
                except Exception:  # config logging must never crash training
                    logger.warning("wandb run-config update failed (non-fatal)", exc_info=True)

        model_logger.on_step_end = _on_step_end_wandb

    ds_train.launch_training_task(accelerator, dataset, model, model_logger, args=args)


if __name__ == "__main__":
    main()
