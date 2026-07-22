"""Patch DiffSynth-Studio's training loop for clean, stateful, global-step resume.

DiffSynth's stock `launch_training_task` (``diffsynth/diffusion/runner.py``) and
``ModelLogger`` only save/restore **model weights** — no global step, optimizer
state, or dataloader position. Under preemption that means every restart re-runs
``for epoch in range(num_epochs): for data in dataloader`` from scratch with a
fresh RNG, so the data prefix is oversampled and "epochs" are meaningless.

This patcher rewrites the loop (via exact-anchor string replacement, validated so
a version mismatch fails loudly) to provide a transactional resume protocol around
Accelerate's model/optimizer state primitives:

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
* State is written to ``accelerate_checkpoints/step-N.incomplete``; the whole tree is
  recursively fsynced and a versioned manifest written before an atomic rename to
  ``step-N``; the previous two committed versions remain. Resume scans only committed
  directories and fails closed on any state/step/contract disagreement. The manifest's
  gating ``contract`` holds only fields whose change makes a resume incorrect; volatile
  facts (library/toolkit/GPU names) are recorded under ``environment`` for diagnostics
  but are NOT hashed, so a dependency bump or a GPU-type fallback can't brick a resume.
* Shuffle, worker seeding, and condition-dropout masks are deterministic by epoch and
  sample index (accelerate's SeedableRandomSampler drives the order), so
  ``skip_first_batches`` yields only the unseen suffix. accelerate itself persists and
  restores per-rank RNG on save_state/load_state (verified for accelerate 1.14).
* A guarded read-only path accepts the old ``accelerate_state`` + ``global_step.json``
  pair only when the restored DeepSpeed engine step agrees with the recorded step.

The stock weights-only ``step-N.safetensors`` saves are kept (eval loads those).

``gradient_accumulation_steps == 1`` is enforced so a global step is exactly one
dataloader iteration and one optimizer step. Idempotent: re-running is a no-op.

Usage:
    python apply_clean_resume_patch.py /path/to/DiffSynth-Studio
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PATCH_MARKER = "[think-gen clean-resume patch]"
SEEDABLE_MARKER = "[think-gen seedable-sampler patch]"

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

# Versioned checkpoint publication. A directory is resumable only after its manifest
# is fsynced inside ``step-N.incomplete`` and that directory is atomically renamed to
# ``step-N``. The previous two committed versions remain until promotion completes.
LOOP_REPLACEMENT = r"""    initialize_deepspeed_gradient_checkpointing(accelerator)
    # [think-gen clean-resume patch] atomic, versioned, fail-closed resume.
    import glob as _tg_glob
    import hashlib as _tg_hashlib
    import importlib.metadata as _tg_metadata
    import json as _tg_json
    import re as _tg_re
    import shutil as _tg_shutil
    import sys as _tg_sys

    if int(accelerator.gradient_accumulation_steps) != 1:
        raise RuntimeError(
            "[clean-resume] exact sample position currently requires "
            "gradient_accumulation_steps == 1"
        )

    _tg_schema = 1
    _tg_steps_per_epoch = max(1, len(dataloader))
    _tg_total_steps = num_epochs * _tg_steps_per_epoch
    _tg_global_step = 0
    _tg_resume_mode = _tg_os.environ.get("THINKGEN_RESUME_MODE", "bitexact").strip().lower()
    if _tg_resume_mode not in {"bitexact", "lora", "off"}:
        raise RuntimeError(
            f"[clean-resume] invalid THINKGEN_RESUME_MODE={_tg_resume_mode!r}; "
            "expected bitexact, lora, or off"
        )
    if _tg_resume_mode == "bitexact" and enable_model_cpu_offload:
        raise RuntimeError(
            "[clean-resume] bitexact mode is unsupported with model CPU offload: "
            "DiffSynth does not register the model with Accelerator in that branch"
        )
    if save_steps is not None and save_steps <= 0:
        raise RuntimeError("[clean-resume] save_steps must be positive or None")

    # Exact-resume shuffle REQUIRES accelerate's seedable sampler: the sample order must
    # be a pure function of (data_seed, epoch), independent of the model RNG that
    # load_state restores. Fail closed if it is off, or if the sampler's configured
    # data_seed disagrees with the loop's _tg_data_seed (a silent desync would reshuffle
    # the epoch on resume and skip_first_batches would skip the WRONG batches). This is
    # the single source-of-truth check; the DataLoader carries no generator of its own.
    _tg_dl_cfg = getattr(accelerator, "dataloader_config", None)
    if _tg_dl_cfg is None or not getattr(_tg_dl_cfg, "use_seedable_sampler", False):
        raise RuntimeError(
            "[clean-resume] use_seedable_sampler must be True for exact resume; set it in "
            "the Accelerator's DataLoaderConfiguration"
        )
    _tg_cfg_data_seed = getattr(_tg_dl_cfg, "data_seed", None)
    if _tg_cfg_data_seed is None or int(_tg_cfg_data_seed) != int(_tg_data_seed):
        raise RuntimeError(
            f"[clean-resume] data_seed desync: sampler={_tg_cfg_data_seed!r} vs "
            f"loop={_tg_data_seed!r}; both must derive from THINKGEN_DATA_SEED"
        )

    _tg_output = model_logger.output_path
    _tg_checkpoint_root = _tg_os.path.join(_tg_output, "accelerate_checkpoints")
    _tg_lora_root = _tg_os.path.join(_tg_output, "lora_resume")
    # Read-only compatibility with checkpoints published by the old split protocol.
    _tg_legacy_state = _tg_os.path.join(_tg_output, "accelerate_state")
    _tg_legacy_step = _tg_os.path.join(_tg_output, "global_step.json")

    def _tg_file_sha256(path):
        digest = _tg_hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _tg_fsync_dir(path):
        flags = _tg_os.O_RDONLY | getattr(_tg_os, "O_DIRECTORY", 0)
        fd = _tg_os.open(path, flags)
        try:
            _tg_os.fsync(fd)
        finally:
            _tg_os.close(fd)

    def _tg_fsync_tree(root):
        # Recursively fsync every file AND directory under `root` (bottom-up). Plain
        # _tg_fsync_dir on the top level does NOT flush DeepSpeed's nested
        # pytorch_model/ shard subdir, so a hard node crash could otherwise commit a
        # dir with truncated shards. Each rank calls this on its own writes.
        for dirpath, _dirnames, filenames in _tg_os.walk(root, topdown=False):
            for name in filenames:
                fpath = _tg_os.path.join(dirpath, name)
                try:
                    fd = _tg_os.open(fpath, _tg_os.O_RDONLY)
                except OSError:
                    continue
                try:
                    _tg_os.fsync(fd)
                finally:
                    _tg_os.close(fd)
            _tg_fsync_dir(dirpath)

    def _tg_atomic_json(path, payload):
        parent = _tg_os.path.dirname(path)
        _tg_os.makedirs(parent, exist_ok=True)
        temp = f"{path}.tmp-{_tg_os.getpid()}"
        with open(temp, "w") as handle:
            _tg_json.dump(payload, handle, sort_keys=True)
            handle.flush()
            _tg_os.fsync(handle.fileno())
        _tg_os.replace(temp, path)
        _tg_fsync_dir(parent)

    def _tg_package_version(name):
        try:
            return _tg_metadata.version(name)
        except _tg_metadata.PackageNotFoundError:
            return "not-installed"

    def _tg_arg(name, default=None):
        return getattr(args, name, default) if args is not None else default

    _tg_metadata_path = _tg_arg("dataset_metadata_path")
    if _tg_metadata_path and _tg_os.path.isfile(_tg_metadata_path):
        _tg_metadata_sha = _tg_file_sha256(_tg_metadata_path)
    elif _tg_metadata_path:
        _tg_metadata_sha = f"missing:{_tg_metadata_path}"
    else:
        _tg_metadata_sha = None

    _tg_trainable = []
    for _tg_name, _tg_param in accelerator.unwrap_model(model).named_parameters():
        if _tg_param.requires_grad:
            _tg_shape = getattr(_tg_param, "ds_shape", _tg_param.shape)
            _tg_trainable.append([_tg_name, [int(dim) for dim in _tg_shape]])
    _tg_trainable.sort()
    _tg_trainable_sha = _tg_hashlib.sha256(
        _tg_json.dumps(_tg_trainable, separators=(",", ":")).encode()
    ).hexdigest()

    _tg_gpu_name = "cpu"
    if torch.cuda.is_available():
        _tg_gpu_name = torch.cuda.get_device_name(accelerator.device)
    # GATING contract: ONLY fields whose change would make a resume INCORRECT. A mismatch
    # fails closed (refuses to resume). num_processes stays here on purpose — a ZeRO
    # optimizer checkpoint cannot be bit-exactly resumed at a different world size.
    _tg_contract = {
        "schema_version": _tg_schema,
        "dataset_length": len(dataset),
        "dataset_metadata_sha256": _tg_metadata_sha,
        "dataset_repeat": _tg_arg("dataset_repeat"),
        "steps_per_epoch": _tg_steps_per_epoch,
        "num_processes": accelerator.num_processes,
        "gradient_accumulation_steps": int(accelerator.gradient_accumulation_steps),
        "seed": int(_tg_os.environ.get("THINKGEN_SEED", "42")),
        "data_seed": _tg_data_seed,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "optimizer_type": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        "scheduler_type": f"{type(scheduler).__module__}.{type(scheduler).__qualname__}",
        "condition_dropout_table": getattr(dataset, "table", None),
        "trainable_parameters_sha256": _tg_trainable_sha,
    }
    # Diagnostics ONLY: recorded in the manifest but NOT hashed/compared, so a PyPI
    # bump (deepspeed/accelerate/transformers) or a GPU-type fallback (e.g. H100->A100)
    # between launch and a days-later resume cannot brick the run on a contract mismatch.
    _tg_environment = {
        "python": _tg_sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "accelerate": _tg_package_version("accelerate"),
        "deepspeed": _tg_package_version("deepspeed"),
        "gpu_name": _tg_gpu_name,
    }
    # Round-trip tuples and version-like string subclasses to JSON primitives so
    # the in-memory contract compares equal to the manifest read after restart.
    _tg_contract = _tg_json.loads(_tg_json.dumps(_tg_contract, sort_keys=True))
    _tg_environment = _tg_json.loads(_tg_json.dumps(_tg_environment, sort_keys=True))
    _tg_contract_sha = _tg_hashlib.sha256(
        _tg_json.dumps(_tg_contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    def _tg_manifest(mode, step, **extra):
        payload = {
            "schema_version": _tg_schema,
            "mode": mode,
            "global_step": int(step),
            "contract": _tg_contract,
            "contract_sha256": _tg_contract_sha,
            "environment": _tg_environment,  # diagnostics only; not gated on resume
        }
        payload.update(extra)
        return payload

    def _tg_read_manifest(path, mode, step):
        try:
            with open(path) as handle:
                payload = _tg_json.load(handle)
        except Exception as exc:
            raise RuntimeError(f"[clean-resume] invalid manifest {path}: {exc}") from exc
        if payload.get("schema_version") != _tg_schema:
            raise RuntimeError(f"[clean-resume] unsupported checkpoint schema in {path}")
        if payload.get("mode") != mode or int(payload.get("global_step", -1)) != step:
            raise RuntimeError(f"[clean-resume] checkpoint name/manifest mismatch in {path}")
        if (
            payload.get("contract_sha256") != _tg_contract_sha
            or payload.get("contract") != _tg_contract
        ):
            old = payload.get("contract", {})
            changed = sorted(
                key for key in set(old) | set(_tg_contract) if old.get(key) != _tg_contract.get(key)
            )
            raise RuntimeError(
                f"[clean-resume] run contract changed for {path}; differing fields={changed}"
            )
        return payload

    def _tg_committed_state_checkpoints():
        checkpoints = []
        if not _tg_os.path.isdir(_tg_checkpoint_root):
            return checkpoints
        for name in _tg_os.listdir(_tg_checkpoint_root):
            path = _tg_os.path.join(_tg_checkpoint_root, name)
            if name.endswith(".incomplete") or name.startswith("latest_checkpoint.json"):
                continue
            match = _tg_re.fullmatch(r"step-(\d+)", name)
            if not match or not _tg_os.path.isdir(path):
                raise RuntimeError(f"[clean-resume] unexpected checkpoint artifact: {path}")
            step = int(match.group(1))
            manifest_path = _tg_os.path.join(path, "resume_metadata.json")
            _tg_read_manifest(manifest_path, "bitexact", step)
            checkpoints.append((step, path))
        return sorted(checkpoints)

    def _tg_lora_checkpoints():
        checkpoints = []
        if not _tg_os.path.isdir(_tg_lora_root):
            return checkpoints
        for name in _tg_os.listdir(_tg_lora_root):
            if name.startswith("latest_checkpoint.json") or ".tmp-" in name:
                continue
            match = _tg_re.fullmatch(r"step-(\d+)\.json", name)
            path = _tg_os.path.join(_tg_lora_root, name)
            if not match or not _tg_os.path.isfile(path):
                raise RuntimeError(f"[clean-resume] unexpected LoRA resume artifact: {path}")
            step = int(match.group(1))
            payload = _tg_read_manifest(path, "lora", step)
            checkpoints.append((step, path, payload))
        return sorted(checkpoints)

    # NOTE: per-rank RNG is handled by accelerate itself. accelerate 1.14's
    # save_accelerator_state writes random_states_{process_index}.pkl for EVERY rank
    # (that RNG write bypasses the main-process gate), and load_state restores each
    # rank's own file — verified against accelerate 1.14 source + a 2-process run. No
    # custom RNG save/restore/assert is needed here; add one back only if the pinned
    # accelerate is downgraded to a version that regresses this.

    def _tg_validate_engine_step(step):
        if getattr(accelerator.state, "deepspeed_plugin", None) is None:
            return
        engine_step = getattr(model, "global_steps", None)
        if engine_step is None or int(engine_step) != int(step):
            raise RuntimeError(
                f"[clean-resume] DeepSpeed state/manifest mismatch: "
                f"engine_step={engine_step!r}, manifest_step={step}"
            )

    def _tg_load_bitexact(state_dir, step):
        try:
            if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
                accelerator.load_state(state_dir, load_module_strict=False)
            else:
                accelerator.load_state(state_dir)
        except Exception as exc:
            raise RuntimeError(
                f"[clean-resume] refusing fresh start: failed to load {state_dir}: {exc}"
            ) from exc
        _tg_validate_engine_step(step)

    _tg_committed = _tg_committed_state_checkpoints()
    _tg_lora_committed = _tg_lora_checkpoints()
    if _tg_resume_mode != "off" and _tg_committed and _tg_lora_committed:
        raise RuntimeError(
            "[clean-resume] mixed bitexact and LoRA resume manifests; use a clean output path"
        )
    if _tg_resume_mode == "bitexact":
        if _tg_committed:
            _tg_global_step, _tg_state_dir = _tg_committed[-1]
            _tg_load_bitexact(_tg_state_dir, _tg_global_step)
        else:
            legacy_state_exists = _tg_os.path.isdir(_tg_legacy_state)
            legacy_step_exists = _tg_os.path.isfile(_tg_legacy_step)
            if legacy_state_exists != legacy_step_exists:
                raise RuntimeError(
                    "[clean-resume] incomplete legacy resume pair; refusing to retrain"
                )
            if legacy_state_exists:
                try:
                    with open(_tg_legacy_step) as handle:
                        _tg_global_step = int(_tg_json.load(handle)["global_step"])
                except Exception as exc:
                    raise RuntimeError("[clean-resume] invalid legacy global_step.json") from exc
                _tg_load_bitexact(_tg_legacy_state, _tg_global_step)
            elif _tg_lora_committed or _tg_glob.glob(
                _tg_os.path.join(_tg_output, "step-*.safetensors")
            ):
                raise RuntimeError(
                    "[clean-resume] model weights exist without bitexact state; "
                    "refusing to retrain or guess a checkpoint position"
                )
        if _tg_global_step:
            model_logger.num_steps = _tg_global_step
            if accelerator.is_main_process:
                print(
                    f"[clean-resume] bitexact RESUMED committed step {_tg_global_step}",
                    flush=True,
                )
    elif _tg_resume_mode == "lora":
        _tg_ckpt_path = None
        if _tg_lora_committed:
            _tg_global_step, _, _tg_lora_meta = _tg_lora_committed[-1]
            _tg_ckpt_path = _tg_os.path.join(_tg_output, _tg_lora_meta["weights_file"])
            if not _tg_os.path.isfile(_tg_ckpt_path):
                raise RuntimeError(f"[clean-resume] missing LoRA weights: {_tg_ckpt_path}")
            if _tg_file_sha256(_tg_ckpt_path) != _tg_lora_meta.get("weights_sha256"):
                raise RuntimeError(f"[clean-resume] LoRA weights hash mismatch: {_tg_ckpt_path}")
        else:
            if _tg_committed:
                raise RuntimeError(
                    "[clean-resume] bitexact checkpoints exist but LoRA mode was requested; "
                    "refusing an implicit mode change"
                )
            _tg_weight_candidates = []
            for _tg_path in _tg_glob.glob(_tg_os.path.join(_tg_output, "step-*.safetensors")):
                _tg_match = _tg_re.fullmatch(
                    r"step-(\d+)\.safetensors", _tg_os.path.basename(_tg_path)
                )
                if _tg_match:
                    _tg_weight_candidates.append((int(_tg_match.group(1)), _tg_path))
            legacy_step_exists = _tg_os.path.isfile(_tg_legacy_step)
            if bool(_tg_weight_candidates) != legacy_step_exists:
                raise RuntimeError(
                    "[clean-resume] uncommitted LoRA artifacts exist; refusing to guess position"
                )
            if legacy_step_exists:
                try:
                    with open(_tg_legacy_step) as handle:
                        _tg_global_step = int(_tg_json.load(handle)["global_step"])
                except Exception as exc:
                    raise RuntimeError("[clean-resume] invalid legacy global_step.json") from exc
                _tg_weight_step, _tg_ckpt_path = max(_tg_weight_candidates)
                if _tg_weight_step != _tg_global_step:
                    raise RuntimeError(
                        f"[clean-resume] legacy LoRA weights/step mismatch: "
                        f"weights={_tg_weight_step}, metadata={_tg_global_step}"
                    )
        if _tg_ckpt_path is not None:
            from safetensors.torch import load_file as _tg_load_file

            try:
                _tg_sd = _tg_load_file(_tg_ckpt_path)
                accelerator.unwrap_model(model).load_state_dict(_tg_sd, strict=False)
            except Exception as exc:
                raise RuntimeError(
                    f"[clean-resume] refusing fresh start: failed to load {_tg_ckpt_path}"
                ) from exc
            model_logger.num_steps = _tg_global_step
            if accelerator.is_main_process:
                print(
                    f"[clean-resume] LoRA weights RESUMED at step {_tg_global_step}; "
                    "optimizer intentionally starts fresh (not bit-exact mode)",
                    flush=True,
                )
    elif accelerator.is_main_process:
        print("[clean-resume] resume explicitly disabled; starting at step 0", flush=True)

    if _tg_resume_mode != "off" and _tg_global_step == 0 and accelerator.is_main_process:
        print(
            f"[clean-resume] fresh output; steps_per_epoch={_tg_steps_per_epoch}",
            flush=True,
        )

    _tg_start_epoch = _tg_global_step // _tg_steps_per_epoch
    for epoch_id in range(_tg_start_epoch, num_epochs):
        # Dataset masks, sample shuffle, and worker base seeds are all explicit epoch
        # functions. persistent_workers=False makes set_epoch visible to spawn workers.
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch_id)
        if hasattr(dataloader, "set_epoch"):
            dataloader.set_epoch(epoch_id)
        elif hasattr(getattr(dataloader, "sampler", None), "set_epoch"):
            dataloader.sampler.set_epoch(epoch_id)

        _tg_epoch_dl = dataloader
        if epoch_id == _tg_start_epoch:
            _tg_resume_in_epoch = _tg_global_step % _tg_steps_per_epoch
            if _tg_resume_in_epoch > 0:
                _tg_epoch_dl = accelerator.skip_first_batches(dataloader, _tg_resume_in_epoch)
                # skip_first_batches builds a NEW DataLoaderShard whose epoch counter
                # starts at zero; re-apply set_epoch so its SeedableRandomSampler yields
                # the same permutation (whose unseen suffix we want) as the un-skipped one.
                if hasattr(_tg_epoch_dl, "set_epoch"):
                    _tg_epoch_dl.set_epoch(epoch_id)
                if accelerator.is_main_process:
                    print(
                        f"[clean-resume] epoch {epoch_id}: skipping "
                        f"{_tg_resume_in_epoch} committed batches",
                        flush=True,
                    )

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

                _tg_is_final = _tg_global_step >= _tg_total_steps
                _tg_is_periodic = (
                    save_steps is not None and _tg_global_step % save_steps == 0
                )
                # on_step_end already wrote periodic weights. Publish final weights
                # in-loop too, so even a non-cadence final step is durable.
                if _tg_is_final and not _tg_is_periodic:
                    model_logger.save_model(
                        accelerator, model, f"step-{_tg_global_step}.safetensors"
                    )

                if _tg_resume_mode != "off" and (_tg_is_periodic or _tg_is_final):
                    if _tg_resume_mode == "bitexact":
                        _tg_os.makedirs(_tg_checkpoint_root, exist_ok=True)
                        _tg_temp = _tg_os.path.join(
                            _tg_checkpoint_root, f"step-{_tg_global_step}.incomplete"
                        )
                        _tg_final = _tg_os.path.join(
                            _tg_checkpoint_root, f"step-{_tg_global_step}"
                        )
                        if _tg_os.path.exists(_tg_final):
                            raise RuntimeError(
                                f"[clean-resume] refusing to overwrite committed {_tg_final}"
                            )
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process and _tg_os.path.exists(_tg_temp):
                            _tg_shutil.rmtree(_tg_temp)
                        accelerator.wait_for_everyone()
                        # save_state writes trainable model + optimizer + scheduler +
                        # per-rank random_states_*.pkl (accelerate handles RNG per rank).
                        accelerator.save_state(
                            _tg_temp, exclude_frozen_parameters=True
                        )
                        accelerator.wait_for_everyone()
                        # Durability: each rank recursively fsyncs its OWN writes (incl.
                        # DeepSpeed's nested pytorch_model/ shards), then a global sync,
                        # so a committed dir can't hold truncated shards after a hard
                        # node crash. Only AFTER that does rank 0 write the manifest and
                        # atomically rename incomplete -> committed.
                        _tg_fsync_tree(_tg_temp)
                        accelerator.wait_for_everyone()
                        _tg_os.sync()
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            _tg_atomic_json(
                                _tg_os.path.join(_tg_temp, "resume_metadata.json"),
                                _tg_manifest("bitexact", _tg_global_step),
                            )
                            _tg_fsync_dir(_tg_temp)
                            _tg_os.replace(_tg_temp, _tg_final)
                            _tg_fsync_dir(_tg_checkpoint_root)
                            _tg_atomic_json(
                                _tg_os.path.join(
                                    _tg_checkpoint_root, "latest_checkpoint.json"
                                ),
                                {
                                    "schema_version": _tg_schema,
                                    "global_step": _tg_global_step,
                                    "directory": _tg_os.path.basename(_tg_final),
                                },
                            )
                            keep = max(
                                2, int(_tg_os.environ.get("THINKGEN_CHECKPOINT_KEEP", "2"))
                            )
                            committed = _tg_committed_state_checkpoints()
                            for _, old_path in committed[:-keep]:
                                _tg_shutil.rmtree(old_path)
                            print(
                                f"[clean-resume] atomically committed bitexact step "
                                f"{_tg_global_step}",
                                flush=True,
                            )
                    else:
                        # ModelLogger has completed the adapter write before this
                        # manifest is published. Hash binds the position to exact bytes.
                        accelerator.wait_for_everyone()
                        _tg_os.sync()
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            _tg_weights_name = f"step-{_tg_global_step}.safetensors"
                            _tg_weights_path = _tg_os.path.join(_tg_output, _tg_weights_name)
                            if not _tg_os.path.isfile(_tg_weights_path):
                                raise RuntimeError(
                                    f"[clean-resume] missing adapter {_tg_weights_path}"
                                )
                            _tg_os.makedirs(_tg_lora_root, exist_ok=True)
                            _tg_lora_meta = _tg_manifest(
                                "lora",
                                _tg_global_step,
                                weights_file=_tg_weights_name,
                                weights_sha256=_tg_file_sha256(_tg_weights_path),
                            )
                            _tg_atomic_json(
                                _tg_os.path.join(
                                    _tg_lora_root, f"step-{_tg_global_step}.json"
                                ),
                                _tg_lora_meta,
                            )
                            _tg_atomic_json(
                                _tg_os.path.join(_tg_lora_root, "latest_checkpoint.json"),
                                {
                                    "schema_version": _tg_schema,
                                    "global_step": _tg_global_step,
                                    "manifest": f"step-{_tg_global_step}.json",
                                },
                            )
                            print(
                                f"[clean-resume] atomically committed LoRA position "
                                f"{_tg_global_step}",
                                flush=True,
                            )
                    accelerator.wait_for_everyone()
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)"""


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
    "    # " + PATCH_MARKER + " spawn workers (picklable collate). persistent_workers=\n"
    "    # False so per-epoch set_epoch reaches freshly spawned workers. Shuffle ORDER is\n"
    "    # driven by accelerate's SeedableRandomSampler (DataLoaderConfiguration data_seed\n"
    "    # + set_epoch), NOT a DataLoader generator, so none is attached here (attaching one\n"
    "    # is a no-op the seedable sampler overrides, and would only invite false confidence).\n"
    "    import multiprocessing as _tg_mp\n"
    "    import operator as _tg_operator\n"
    "    _tg_data_seed = int(_tg_os.environ.get(\n"
    '        "THINKGEN_DATA_SEED", _tg_os.environ.get("THINKGEN_SEED", "42")))\n'
    "    if num_workers and num_workers > 0:\n"
    "        dataloader = torch.utils.data.DataLoader(\n"
    "            dataset, shuffle=True, collate_fn=_tg_operator.itemgetter(0),\n"
    '            num_workers=num_workers, multiprocessing_context=_tg_mp.get_context("spawn"),\n'
    "            persistent_workers=False, prefetch_factor=2)\n"
    "    else:\n"
    "        dataloader = torch.utils.data.DataLoader(\n"
    "            dataset, shuffle=True, collate_fn=_tg_operator.itemgetter(0), "
    "num_workers=num_workers)\n"
)


# Stock DiffSynth entrypoints build the Accelerator themselves. SeedableRandomSampler
# makes shuffle order depend on (data seed, epoch), not on the restored model RNG.
ACCELERATOR_ANCHOR = """    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
"""
ACCELERATOR_REPLACEMENT = """    # [think-gen seedable-sampler patch] exact shuffle on resume.
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_config=accelerate.DataLoaderConfiguration(
            use_seedable_sampler=True,
            data_seed=int(
                os.environ.get("THINKGEN_DATA_SEED", os.environ.get("THINKGEN_SEED", "42"))
            ),
        ),
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
"""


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


def patch_train_entrypoint(train_path: Path) -> bool:
    """Enable Accelerate's deterministic sampler in the stock WAN entrypoint."""
    src = train_path.read_text()
    if SEEDABLE_MARKER in src:
        logger.info("Already patched (marker present): %s", train_path)
        return False
    count = src.count(ACCELERATOR_ANCHOR)
    if count != 1:
        logger.error(
            "Accelerator anchor found %d times (expected 1) in %s — DiffSynth version "
            "mismatch; refusing to patch.",
            count,
            train_path,
        )
        sys.exit(2)
    train_path.write_text(src.replace(ACCELERATOR_ANCHOR, ACCELERATOR_REPLACEMENT, 1))
    logger.info("Patched %s", train_path)
    return True


def main() -> None:
    """Patch DiffSynth's runner, video decoder, and stock WAN entrypoint in place."""
    if len(sys.argv) != 2:
        logger.error("Usage: python apply_clean_resume_patch.py /path/to/DiffSynth-Studio")
        sys.exit(1)
    root = Path(sys.argv[1])
    runner_path = root / "diffsynth" / "diffusion" / "runner.py"
    operators_path = root / "diffsynth" / "core" / "data" / "operators.py"
    train_path = root / "examples" / "wanvideo" / "model_training" / "train.py"
    for p in (runner_path, operators_path, train_path):
        if not p.is_file():
            logger.error("expected file not found: %s", p)
            sys.exit(1)
    changed = patch_runner(runner_path)
    changed_op = patch_operators(operators_path)
    changed_train = patch_train_entrypoint(train_path)
    logger.info(
        "Done (runner: %s, operators: %s, WAN entrypoint: %s).",
        "modified" if changed else "no-op",
        "modified" if changed_op else "no-op",
        "modified" if changed_train else "no-op",
    )


if __name__ == "__main__":
    main()
