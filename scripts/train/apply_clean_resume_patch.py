"""Patch DiffSynth-Studio's training loop for clean, stateful, global-step resume.

DiffSynth's stock `launch_training_task` (``diffsynth/diffusion/runner.py``) and
``ModelLogger`` only save/restore **model weights** — no global step, optimizer
state, or dataloader position. Under preemption that means every restart re-runs
``for epoch in range(num_epochs): for data in dataloader`` from scratch with a
fresh RNG, so the data prefix is oversampled and "epochs" are meaningless.

This patcher rewrites the loop (via exact-anchor string replacement, validated so
a version mismatch fails loudly) to do the canonical Accelerate resumable-training
recipe:

* ``set_seed`` **before** ``accelerator.prepare`` so the per-epoch shuffle is
  reproducible across process restarts.
* resume at the ``save_steps`` cadence, selected by ``THINKGEN_RESUME_MODE``:
    - ``bitexact`` (default): ``accelerator.save_state``/``load_state`` with
      ``exclude_frozen_parameters=True`` — keeps model+optimizer+scheduler+RNG for the
      TRAINABLE params but DROPS the frozen-base fp32 master (the ~30-80GB blob whose
      cephfs read deadlocked the old full save_state). Bit-exact.
    - ``lora``: no ``save_state``; weights resume from the newest ``step-N.safetensors``
      ModelLogger already writes (the adapter), optimizer restarts fresh. LoRA-only.
    - ``off``: no resume; always start from step 0.
* a persisted ``global_step`` (``global_step.json``) → on resume compute
  ``start_epoch`` and ``resume_in_epoch`` and use ``dataloader.set_epoch`` +
  ``accelerator.skip_first_batches`` to fast-forward to the exact spot (bitexact & lora).

The stock weights-only ``step-N.safetensors`` saves are kept (eval loads those).

Assumptions: ``gradient_accumulation_steps == 1`` (our baseline config) so a
"global step" == one dataloader iteration == one optimizer step; ``save_steps`` is
set (not per-epoch). Idempotent: re-running is a no-op once patched.

Usage:
    python apply_clean_resume_patch.py /path/to/DiffSynth-Studio
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PATCH_MARKER = "[think-gen clean-resume patch]"

# --- Anchor 1: insert set_seed BEFORE the optimizer is built (which is before
# accelerator.prepare), so the prepared dataloader's shuffle is reproducible. ---
SEED_ANCHOR = "    optimizer_class = get_optimizer_class(customized_optimizer)\n"
SEED_INSERT = (
    "    # " + PATCH_MARKER + " deterministic shuffle so skip_first_batches resumes\n"
    "    # the exact same sample order after a preemption/restart.\n"
    "    import os as _tg_os\n"
    "    from accelerate.utils import set_seed as _tg_set_seed\n"
    '    _tg_set_seed(int(_tg_os.environ.get("THINKGEN_SEED", "42")))\n'
)

# --- Anchor 2: replace the whole stock training loop with the clean-resume loop. ---
LOOP_ANCHOR = """    initialize_deepspeed_gradient_checkpointing(accelerator)
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)"""

LOOP_REPLACEMENT = (
    """    initialize_deepspeed_gradient_checkpointing(accelerator)
    # """
    + PATCH_MARKER
    + """ global-step stateful resume (clean epochs under preemption).
    import json as _tg_json
    _tg_state_dir = _tg_os.path.join(model_logger.output_path, "accelerate_state")
    _tg_gstep_file = _tg_os.path.join(model_logger.output_path, "global_step.json")
    _tg_steps_per_epoch = max(1, len(dataloader))
    _tg_global_step = 0
    # THINKGEN_RESUME_MODE picks how a preempted run resumes (default bitexact):
    #   bitexact - save_state/load_state with exclude_frozen_parameters=True: keeps
    #              model+optimizer+scheduler+RNG for the TRAINABLE params but DROPS the
    #              frozen-base fp32 master (the ~30-80GB blob whose cephfs read
    #              deadlocked the old full save_state). Bit-exact.
    #   lora     - no save_state; weights resume from the newest step-N.safetensors that
    #              on_step_end already writes (the adapter), optimizer restarts fresh.
    #   off      - no resume; always start at step 0.
    # global_step.json is persisted for bitexact AND lora so data position (set_epoch +
    # skip_first_batches) is restored either way.
    _tg_resume_mode = _tg_os.environ.get("THINKGEN_RESUME_MODE", "bitexact").strip().lower()
    _tg_can_resume = _tg_os.path.exists(_tg_gstep_file)
    if _tg_resume_mode == "bitexact" and _tg_can_resume and _tg_os.path.isdir(_tg_state_dir):
        try:
            # SMOKE-VALIDATE: confirm the installed accelerate forwards load_module_strict
            # (and exclude_frozen_parameters on save) to the DeepSpeed engine; if it
            # raises TypeError, fall back to engine.load_checkpoint/save_checkpoint.
            accelerator.load_state(_tg_state_dir, load_module_strict=False)
            with open(_tg_gstep_file) as _f:
                _tg_global_step = int(_tg_json.load(_f)["global_step"])
            model_logger.num_steps = _tg_global_step
            if accelerator.is_main_process:
                print(f"[clean-resume] bitexact RESUMED: global_step={_tg_global_step} "
                      f"(of {_tg_steps_per_epoch}/epoch)", flush=True)
        except Exception as _e:
            if accelerator.is_main_process:
                print(f"[clean-resume] bitexact load failed ({_e!r}); fresh start",
                      flush=True)
            _tg_global_step = 0
    elif _tg_resume_mode == "lora" and _tg_can_resume:
        try:
            import glob as _tg_glob, re as _tg_re
            from safetensors.torch import load_file as _tg_load_file
            _tg_pat = _tg_os.path.join(model_logger.output_path, "step-*.safetensors")
            _tg_cands = []
            for _tg_p in _tg_glob.glob(_tg_pat):
                _tg_m = _tg_re.fullmatch(r"step-(\\d+)\\.safetensors", _tg_os.path.basename(_tg_p))
                if _tg_m:
                    _tg_cands.append((int(_tg_m.group(1)), _tg_p))
            if not _tg_cands:
                raise FileNotFoundError("no step-N.safetensors adapter to resume from")
            _tg_ckpt_step, _tg_ckpt_path = max(_tg_cands)
            _tg_sd = _tg_load_file(_tg_ckpt_path)
            accelerator.unwrap_model(model).load_state_dict(_tg_sd, strict=False)
            with open(_tg_gstep_file) as _f:
                _tg_global_step = int(_tg_json.load(_f)["global_step"])
            model_logger.num_steps = _tg_global_step
            if accelerator.is_main_process:
                print(f"[clean-resume] lora RESUMED {_tg_ckpt_path} (step {_tg_ckpt_step}); "
                      f"global_step={_tg_global_step}; fresh optimizer", flush=True)
        except Exception as _e:
            if accelerator.is_main_process:
                print(f"[clean-resume] lora resume failed ({_e!r}); starting fresh", flush=True)
            _tg_global_step = 0
    else:
        if accelerator.is_main_process:
            _tg_reason = ("resume DISABLED (THINKGEN_RESUME_MODE=off); starting from step 0"
                          if _tg_resume_mode == "off"
                          else f"fresh start (mode={_tg_resume_mode}, no resume state)")
            print(f"[clean-resume] {_tg_reason}; steps_per_epoch={_tg_steps_per_epoch}", flush=True)
    _tg_start_epoch = _tg_global_step // _tg_steps_per_epoch
    for epoch_id in range(_tg_start_epoch, num_epochs):
        # Deterministic per-epoch shuffle so skip_first_batches resumes the exact
        # same order. Mirror Video-Reason/VBVR-Wan2.2 (sampler.set_epoch); newer
        # accelerate exposes set_epoch on the DataLoaderShard itself.
        if hasattr(dataloader, "set_epoch"):
            dataloader.set_epoch(epoch_id)
        elif hasattr(getattr(dataloader, "sampler", None), "set_epoch"):
            dataloader.sampler.set_epoch(epoch_id)
        _tg_epoch_dl = dataloader
        if epoch_id == _tg_start_epoch:
            _tg_resume_in_epoch = _tg_global_step % _tg_steps_per_epoch
            if _tg_resume_in_epoch > 0:
                _tg_epoch_dl = accelerator.skip_first_batches(dataloader, _tg_resume_in_epoch)
                if accelerator.is_main_process:
                    print(f"[clean-resume] epoch {epoch_id}: skipping {_tg_resume_in_epoch} "
                          f"already-seen batches", flush=True)
        for data in tqdm(_tg_epoch_dl):
            with accelerator.accumulate(model):
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                _tg_global_step = model_logger.num_steps
                # FINAL checkpoint, saved IN-LOOP the instant the last optimizer step
                # finishes -> on disk before any post-loop teardown or preemption (do NOT
                # rely on the post-loop on_training_end, which never runs under a node/GPU
                # kill). Routed through the SAME ModelLogger.save_model the periodic step-N
                # saves use (its own wait_for_everyone + stage-aware accelerator.get_state_dict
                # + export_trainable_state_dict + safetensors-with-metadata), so the final
                # checkpoint is the same kind of file as every intermediate save (ZeRO-3 safe,
                # shared-tensor safe, metadata-tagged). Idempotent if the last step also lands
                # on a save_steps boundary. Guarded so a save hiccup can't crash the run.
                if _tg_global_step >= num_epochs * _tg_steps_per_epoch:
                    try:
                        model_logger.save_model(
                            accelerator, model, f"step-{_tg_global_step}.safetensors")
                        if accelerator.is_main_process:
                            print(f"[clean-resume] FINAL checkpoint saved in-loop "
                                  f"(step {_tg_global_step}, via ModelLogger.save_model)",
                                  flush=True)
                    except Exception as _tg_e:
                        if accelerator.is_main_process:
                            print(f"[clean-resume] in-loop final save FAILED ({_tg_e!r})",
                                  flush=True)
                if (save_steps is not None and _tg_global_step % save_steps == 0
                        and _tg_resume_mode != "off"):
                    # bitexact: write the TRAINABLE DeepSpeed state (exclude_frozen drops
                    # the ~30-80GB frozen-base fp32 master that deadlocked cephfs). lora:
                    # write nothing here (step-N.safetensors already saved by on_step_end).
                    # Both then persist global_step.json (after the save completes, so it
                    # never points at a partial dir) for data-position resume.
                    if _tg_resume_mode == "bitexact":
                        # Clear the dir first so the trainable state OVERWRITES (bounded
                        # disk) instead of piling up per-step tag subdirs.
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            import shutil as _tg_shutil
                            _tg_shutil.rmtree(_tg_state_dir, ignore_errors=True)
                        accelerator.wait_for_everyone()
                        # exclude_frozen_parameters drops the frozen-base fp32 master (the
                        # ~30-80GB blob that deadlocked cephfs). If the installed accelerate
                        # doesn't forward the kwarg it raises TypeError identically on every
                        # rank (checked before any collective op), so fall back to a full
                        # save_state -- bigger, but the job keeps running instead of the whole
                        # thing crashing at the first save boundary.
                        try:
                            accelerator.save_state(
                                _tg_state_dir, exclude_frozen_parameters=True)
                        except TypeError:
                            if accelerator.is_main_process:
                                print("[clean-resume] exclude_frozen_parameters unsupported "
                                      "by this accelerate; full save_state fallback "
                                      "(larger checkpoint)", flush=True)
                            accelerator.save_state(_tg_state_dir)
                        # Flush to cephfs before decode resumes: save_state returns while
                        # writeback is still async, which saturates cephfs and stalls the
                        # next video's ffmpeg open -> imageio timeout -> crash. os.sync()
                        # blocks until the flush completes so decode resumes on a quiet fs.
                        _tg_os.sync()
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        with open(_tg_gstep_file, "w") as _f:
                            _tg_json.dump({"global_step": _tg_global_step}, _f)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)"""
)


# --- Anchor 4 (runner.py): enable prefetching DataLoader workers for video decode.
# The stock loader passes num_workers but with collate_fn=lambda (unpicklable -> can't
# use a spawn context) and no multiprocessing_context, so workers>0 forks imageio's
# ffmpeg subprocess, which doesn't reinitialize cleanly across fork. Switch to a SPAWN
# context + a picklable collate (operator.itemgetter(0) == lambda x: x[0]) so workers
# prefetch+decode off the GPU critical path (num_workers=0 synchronous decode starves
# the GPUs). Only kicks in when num_workers>0; otherwise identical to stock. ---
DATALOADER_ANCHOR = (
    "    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, "
    "collate_fn=lambda x: x[0], num_workers=num_workers)\n"
)
DATALOADER_REPLACEMENT = (
    "    # " + PATCH_MARKER + " spawn-context prefetch workers (picklable collate).\n"
    "    import multiprocessing as _tg_mp\n"
    "    import operator as _tg_operator\n"
    "    if num_workers and num_workers > 0:\n"
    "        dataloader = torch.utils.data.DataLoader(\n"
    "            dataset, shuffle=True, collate_fn=_tg_operator.itemgetter(0),\n"
    '            num_workers=num_workers, multiprocessing_context=_tg_mp.get_context("spawn"),\n'
    "            persistent_workers=True, prefetch_factor=2)\n"
    "    else:\n"
    "        dataloader = torch.utils.data.DataLoader(\n"
    "            dataset, shuffle=True, collate_fn=_tg_operator.itemgetter(0), "
    "num_workers=num_workers)\n"
)


# --- Anchor 3 (separate file: diffsynth/core/data/operators.py): make video decode
# resilient to transient imageio/ffmpeg failures ("Could not load meta information")
# that occur under I/O / memory pressure — e.g. right after an ~80GB DeepSpeed
# save_state bursts cephfs — which otherwise crash the whole multi-GPU job. ---
DECODE_ANCHOR = """    def get_reader(self, data: str):
        return imageio.get_reader(data)
"""
DECODE_REPLACEMENT = (
    """    def get_reader(self, data: str):
        # """
    + PATCH_MARKER
    + """ retry transient imageio/ffmpeg failures
        # ("Could not load meta information") under I/O/memory pressure (e.g. right
        # after an ~80GB save_state bursts cephfs) so one transient decode failure
        # doesn't crash the whole job. A genuinely corrupt video still raises after.
        import time as _tg_time
        _tg_last = None
        for _tg_attempt in range(6):
            try:
                return imageio.get_reader(data)
            except (OSError, IOError) as _tg_e:
                _tg_last = _tg_e
                _tg_time.sleep(2.0 * (_tg_attempt + 1))
        raise _tg_last
"""
)


def patch_operators(operators_path: Path) -> bool:
    """Add a transient-failure retry to DiffSynth's video get_reader.

    Args:
        operators_path: Path to ``diffsynth/core/data/operators.py``.

    Returns:
        True if the file was modified, False if it was already patched.

    Raises:
        SystemExit: if the anchor is missing or non-unique (version mismatch).
    """
    src = operators_path.read_text()
    if PATCH_MARKER in src:
        logger.info("Already patched (marker present): %s", operators_path)
        return False
    count = src.count(DECODE_ANCHOR)
    if count != 1:
        logger.error(
            "Decode anchor found %d times (expected 1) in %s — DiffSynth version "
            "mismatch; refusing to patch.",
            count,
            operators_path,
        )
        sys.exit(2)
    src = src.replace(DECODE_ANCHOR, DECODE_REPLACEMENT, 1)
    operators_path.write_text(src)
    logger.info("Patched %s", operators_path)
    return True


def patch_runner(runner_path: Path) -> bool:
    """Apply the clean-resume patch to a DiffSynth runner.py.

    Args:
        runner_path: Path to ``diffsynth/diffusion/runner.py``.

    Returns:
        True if the file was modified, False if it was already patched.

    Raises:
        SystemExit: if an anchor is missing or non-unique (version mismatch).
    """
    src = runner_path.read_text()
    if PATCH_MARKER in src:
        logger.info("Already patched (marker present): %s", runner_path)
        return False

    for name, anchor in (
        ("seed", SEED_ANCHOR),
        ("loop", LOOP_ANCHOR),
        ("dataloader", DATALOADER_ANCHOR),
    ):
        count = src.count(anchor)
        if count != 1:
            logger.error(
                "Anchor '%s' found %d times (expected 1) in %s — DiffSynth version "
                "mismatch; refusing to patch.",
                name,
                count,
                runner_path,
            )
            sys.exit(2)

    src = src.replace(SEED_ANCHOR, SEED_INSERT + SEED_ANCHOR, 1)
    src = src.replace(LOOP_ANCHOR, LOOP_REPLACEMENT, 1)
    src = src.replace(DATALOADER_ANCHOR, DATALOADER_REPLACEMENT, 1)
    runner_path.write_text(src)
    logger.info("Patched %s", runner_path)
    return True


def main() -> None:
    """Patch DiffSynth in place: clean-resume (runner.py) + decode-retry (operators.py)."""
    if len(sys.argv) != 2:
        logger.error("Usage: python apply_clean_resume_patch.py /path/to/DiffSynth-Studio")
        sys.exit(1)
    root = Path(sys.argv[1])
    runner_path = root / "diffsynth" / "diffusion" / "runner.py"
    operators_path = root / "diffsynth" / "core" / "data" / "operators.py"
    for p in (runner_path, operators_path):
        if not p.is_file():
            logger.error("expected file not found: %s", p)
            sys.exit(1)
    changed = patch_runner(runner_path)
    changed_op = patch_operators(operators_path)
    logger.info(
        "Done (runner: %s, operators: %s).",
        "modified" if changed else "no-op",
        "modified" if changed_op else "no-op",
    )


if __name__ == "__main__":
    main()
