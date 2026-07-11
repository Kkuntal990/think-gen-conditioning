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
the loop. The clean-resume patch's ``accelerate_state`` separately holds the full
model+optimizer for preemption resume.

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
import random
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class _TextDropoutDataset:
    """Wrap a dataset so each item's ``prompt`` is emptied with probability ``p``.

    ControlNet-style text dropout (the S1 sweep axis): on a dropped sample the umT5
    prompt becomes ``""`` (the empty/negative embedding, same as CFG uncond), so the
    ONLY route to the semantics is the VLM branch — the pressure that stops the
    redundant branch from being muted. Emptying the string (not deleting the key)
    keeps DiffSynth's ``parse_extra_inputs`` happy. Module-level + picklable for the
    clean-resume spawn DataLoader workers; each worker's RNG diverges naturally.
    """

    def __init__(self, base: object, p: float) -> None:
        self.base = base
        self.p = p

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        d = self.base[i]
        if self.p > 0 and isinstance(d, dict) and "prompt" in d and random.random() < self.p:
            d = dict(d)
            d["prompt"] = ""
        return d

    def __getattr__(self, name: str):
        # Delegate anything we don't define to the wrapped dataset — DiffSynth's
        # runner reads ``dataset.load_from_cache`` (a bool flag), and any other
        # dataset-protocol attribute must pass through too. Iteration still goes
        # via the DataLoader -> our __getitem__, so text-dropout is preserved.
        # Read base from __dict__ to avoid recursing through __getattr__ before it
        # is set (e.g. while a spawn worker unpickles this wrapper).
        try:
            base = self.__dict__["base"]
        except KeyError:  # pragma: no cover - only during half-built unpickle
            raise AttributeError(name) from None
        return getattr(base, name)


def _run_text_rescue_probe(net, probe: dict, monitor, seed: int = 20260710) -> tuple:
    """Two seeded no-grad forwards of a fixed sample with the text dropped.

    Returns ``(loss_null_text_plan, loss_null_text_null_plan)``. Both forwards drop
    the text (``prompt=""``) and use the SAME noise + timestep (``FlowMatchSFTLoss``
    draws both from torch's global RNG, so re-seeding before each call aligns them),
    leaving the plan the ONLY difference — the decisive semantic test. The plan is
    nulled via ``monitor._null_plan`` (model_fn stashes None) rather than by popping
    the feature key, because DiffSynth's parse_extra_inputs indexes the data dict.
    ``net`` must be the UNWRAPPED module (not the DeepSpeed engine) so the extra
    forwards raise no engine-level collectives; ZeRO-2 keeps params replicated, so a
    main-rank-only forward is safe (same as the utilization counterfactual). The
    caller suspends the monitor (no dose/util/tick) and saves/restores RNG state.
    """
    import torch

    d = dict(probe)
    d["prompt"] = ""  # null text for both forwards
    try:
        monitor._null_plan = False  # plan present
        torch.manual_seed(seed)
        loss_plan = float(net(d))
        monitor._null_plan = True  # plan nulled (key kept for parse_extra_inputs)
        torch.manual_seed(seed)
        loss_null = float(net(dict(d)))
    finally:
        monitor._null_plan = False
    return loss_plan, loss_null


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

    from think_gen.connector import VLMWanConnector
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
        "--text_dropout",
        type=float,
        default=0.0,
        help="Prob. of emptying the umT5 prompt per sample (ControlNet-style; the S1 "
        "sweep axis). 0 = arm A (plumbing only); 0.5 = arm B (force the plan to carry "
        "semantics when text is dropped).",
    )
    parser.add_argument(
        "--text_rescue_every",
        type=int,
        default=0,
        help="Cadence (steps) of the DECISIVE text-rescue probe on the main rank: a "
        "fixed sample forwarded twice under no_grad with the text dropped — once with "
        "the plan, once with the plan nulled — same seeded noise/timestep. Records "
        "text_rescue = loss(null_text, plan) - loss(null_text, null_plan); NEGATIVE "
        "means the plan carries usable semantics. 0 disables. Rounded UP to a multiple "
        "of --metrics_every so every flushed record carries a fresh value.",
    )
    args = parser.parse_args()
    if args.task not in ("sft", "sft:train"):
        raise SystemExit(f"VLM-cond wrapper supports task=sft, got {args.task!r}")

    vlm_base = args.vlm_cache_base or args.dataset_base_path

    # --- Accelerator (DiffSynth train.py + a longer PG timeout) ---
    # Two collectives can run long: the DeepSpeed-init rendezvous (ctrbt died here on
    # the default ~10min store timeout under cephfs contention) and the feature_mean
    # all-reduce below (ranks finish their calib shards at different times on uneven
    # nodes). Both run on the default PG, so raise its timeout to absorb them.
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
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
    if args.text_dropout > 0:  # S1 arm B: force the plan to carry semantics
        dataset = _TextDropoutDataset(dataset, args.text_dropout)
        logger.info("text dropout enabled: p=%.2f (prompt -> '' per sample)", args.text_dropout)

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
        d_vlm=d_vlm, n_tap_layers=n_tap, d_dit=pipe.dit.dim, num_latents=args.vlm_num_latents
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

        rels = []
        with open(args.dataset_metadata_path, newline="") as f:
            for row in _csv.DictReader(f):
                rels.append(row["vlm_feature"])
                if len(rels) >= args.vlm_calib_samples:
                    break
        # Strided shard so each rank gets an even spread across the (ordered) set.
        shard = rels[accelerator.process_index :: accelerator.num_processes]

        def _stream_shard():
            for r in shard:
                yield torch.load(
                    os.path.join(vlm_base, r), map_location="cpu", weights_only=False
                )["hidden"]

        total, n_tokens, n_caches = connector.partial_feature_sum(_stream_shard())
        if accelerator.num_processes > 1:
            import torch.distributed as dist

            # Pack [sum.flatten(), n_tokens] into one fp64 tensor for a single
            # all-reduce on the default PG (raised timeout absorbs node skew).
            packed = torch.cat(
                [total.reshape(-1), total.new_tensor([float(n_tokens)])]
            ).to(accelerator.device)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            total = packed[:-1].reshape(total.shape).cpu()
            n_tokens = int(packed[-1].item())
        connector.set_feature_mean_from_sum(total, n_tokens)
        if accelerator.is_main_process:
            logger.info(
                "fitted feature_mean over %d caches (%d ranks x ~%d, %d tokens): "
                "|mean| per layer = %s",
                len(rels),
                accelerator.num_processes,
                len(shard),
                n_tokens,
                [round(float(connector.feature_mean[i].abs().mean()), 3) for i in range(n_tap)],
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
    model.trainable_modules = lambda: [p for p in model.parameters() if p.requires_grad]

    def export_trainable_state_dict(state_dict, remove_prefix=None):
        want = {n for n, p in model.named_parameters() if p.requires_grad}
        out = {k: v for k, v in state_dict.items() if k in want}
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
    # Decisive text-rescue probe (main rank): wrap the logger's per-step hook so
    # every `tr_every` steps a FIXED sample is forwarded twice with the text
    # dropped — plan vs null-plan — logging text_rescue. tr_every is rounded up to
    # a multiple of metrics_every so a probe always lands on a flush step (its
    # value then appears in the next flushed record). Monitor suspended (no dose/
    # util/tick) and RNG saved+restored so the training noise stream is untouched;
    # runs on the unwrapped module (no DeepSpeed collectives) and never crashes
    # training. metrics_every>0 here (monitor is not None), so no div-by-zero.
    if monitor is not None and args.text_rescue_every > 0:
        tr_every = args.metrics_every * max(1, -(-args.text_rescue_every // args.metrics_every))
        probe_batch = dataset[0] if accelerator.is_main_process else None
        _orig_on_step_end = model_logger.on_step_end

        def _on_step_end(acc, mdl, save_steps=None, **kwargs):
            _orig_on_step_end(acc, mdl, save_steps=save_steps, **kwargs)
            if not (acc.is_main_process and model_logger.num_steps % tr_every == 0):
                return
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            monitor._suspended = True
            try:
                lp, ln = _run_text_rescue_probe(acc.unwrap_model(mdl), probe_batch, monitor)
                monitor.record_text_rescue(lp, ln)
            except Exception as exc:  # aux probe must NEVER crash training
                logger.warning(
                    "text-rescue probe failed @ step %d: %r", model_logger.num_steps, exc
                )
            finally:
                monitor._suspended = False
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)

        model_logger.on_step_end = _on_step_end
        if accelerator.is_main_process:
            logger.info(
                "text-rescue probe: every %d steps (fixed sample, null-text +/- plan)", tr_every
            )

    ds_train.launch_training_task(accelerator, dataset, model, model_logger, args=args)


if __name__ == "__main__":
    main()
