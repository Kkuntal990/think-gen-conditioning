"""Guards for the consolidated THINKGEN_RESUME_MODE contract + launcher validation.

apply_clean_resume_patch.py is stdlib-only (logging/sys/pathlib), so it loads via
importlib with no heavy deps; we assert its embedded loop supports the 3 resume modes
and dropped the old skip-resume flag. The launcher guard (lora resume is LoRA-only) is
checked by running it and asserting it errors before any staging/kubectl.
"""

from __future__ import annotations

import base64
import importlib.util
import operator
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PATCH = _ROOT / "scripts" / "train" / "apply_clean_resume_patch.py"
_spec = importlib.util.spec_from_file_location("acr_patch_mod", _PATCH)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)


def test_loop_replacement_has_three_modes_and_no_skip_resume() -> None:
    body = _mod.LOOP_REPLACEMENT
    assert "THINKGEN_RESUME_MODE" in body
    assert "THINKGEN_SKIP_RESUME" not in body  # old flag fully removed
    for mode in ("bitexact", "lora", "off"):
        assert mode in body, mode
    assert "exclude_frozen_parameters" in body  # bitexact drops the frozen base
    assert "load_module_strict" in body  # bitexact load tolerates the missing base


def test_bitexact_publication_is_versioned_atomic_and_fail_closed() -> None:
    body = _mod.LOOP_REPLACEMENT
    assert "step-{_tg_global_step}.incomplete" in body
    assert "resume_metadata.json" in body
    assert "_tg_os.replace(_tg_temp, _tg_final)" in body
    assert "latest_checkpoint.json" in body
    assert "THINKGEN_CHECKPOINT_KEEP" in body
    assert "refusing fresh start" in body
    assert "DeepSpeed state/manifest mismatch" in body
    assert "legacy LoRA weights/step mismatch" in body
    assert "weights_sha256" in body
    # Durability (Fix 5): the whole checkpoint tree (incl. DeepSpeed's nested shard
    # subdir) is recursively fsynced before the manifest write + atomic rename.
    assert "_tg_fsync_tree(_tg_temp)" in body
    # Contract split (Fix 2): volatile facts are recorded under `environment` but NOT
    # hashed/gated, so a dependency bump or GPU-type fallback can't brick a resume.
    assert '"environment": _tg_environment' in body
    assert "Diagnostics ONLY" in body
    # Per-rank RNG is delegated to accelerate (custom save/assert removed, Fix 4).
    assert "_tg_save_rank_rng" not in body


def test_data_loading_uses_seedable_sampler_and_epoch_reset() -> None:
    replacement = _mod.DATALOADER_REPLACEMENT
    # Fix 3: no DataLoader generator — the SeedableRandomSampler drives order; a loader
    # generator is an inert no-op it overrides. persistent_workers=False keeps per-epoch
    # set_epoch visible to freshly spawned workers.
    assert "generator=_tg_data_generator" not in replacement
    assert "THINKGEN_DATA_SEED" in replacement
    assert "persistent_workers=False" in replacement
    body = _mod.LOOP_REPLACEMENT
    assert "dataset.set_epoch(epoch_id)" in body
    assert "_tg_epoch_dl.set_epoch(epoch_id)" in body
    assert "dataloader.generator.manual_seed" not in body  # inert plumbing removed
    # Fail-closed single-source-of-truth guard on the shuffle mechanism (Fix 3):
    assert "use_seedable_sampler must be True" in body
    assert "data_seed desync" in body


def test_dataloader_iterator_does_not_consume_model_rng() -> None:
    import torch

    torch.manual_seed(1234)
    model_rng = torch.get_rng_state().clone()
    data_rng = torch.Generator().manual_seed(77)
    loader = torch.utils.data.DataLoader(
        list(range(20)), shuffle=True, batch_size=1, generator=data_rng
    )
    iterator = iter(loader)
    next(iterator)
    assert torch.equal(torch.get_rng_state(), model_rng)


def test_seedable_shuffle_resume_yields_exact_unseen_suffix() -> None:
    import torch
    from accelerate import Accelerator, DataLoaderConfiguration

    accelerator = Accelerator(
        cpu=True,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=314),
    )

    def prepared_loader():
        generator = torch.Generator().manual_seed(314)
        loader = torch.utils.data.DataLoader(
            list(range(40)), batch_size=1, shuffle=True, generator=generator
        )
        return accelerator.prepare(loader)

    uninterrupted = prepared_loader()
    uninterrupted.set_epoch(3)
    uninterrupted.generator.manual_seed(314 + 3)
    full_order = [int(item.item()) for item in uninterrupted]

    reconstructed = prepared_loader()
    reconstructed.set_epoch(3)
    reconstructed.generator.manual_seed(314 + 3)
    resumed = accelerator.skip_first_batches(reconstructed, 13)
    # This mirrors the load-bearing reset in LOOP_REPLACEMENT: the new shard made
    # by skip_first_batches starts at epoch 0 unless it is reset explicitly.
    resumed.set_epoch(3)
    resumed.generator.manual_seed(314 + 3)
    resumed_order = [int(item.item()) for item in resumed]
    assert resumed_order == full_order[13:]
    assert not set(resumed_order) & set(full_order[:13])


def test_cpu_checkpoint_resume_matches_uninterrupted_and_uses_only_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the embedded loop with real Accelerator model/optimizer state.

    The first run dies immediately after the step-2 checkpoint. Reconstruction must
    load that commit, skip its two sample IDs, and land on the exact uninterrupted
    final parameter. This is CPU-only but executes the actual publication/resume code.
    """
    import torch
    from accelerate import Accelerator, DataLoaderConfiguration
    from accelerate.utils import set_seed

    namespace = {
        "_tg_os": os,
        "initialize_deepspeed_gradient_checkpointing": lambda accelerator: None,
        "torch": torch,
        "tqdm": lambda values: values,
    }
    signature = (
        "def run(accelerator, dataset, model, model_logger, learning_rate, "
        "weight_decay, optimizer, scheduler, dataloader, save_steps, num_epochs, "
        "_tg_data_seed, enable_model_cpu_offload=False, args=None):\n"
    )
    exec(signature + _mod.LOOP_REPLACEMENT + "\n", namespace)
    run = namespace["run"]

    class ToyDataset(torch.utils.data.Dataset):
        load_from_cache = False

        def __len__(self):
            return 6

        def __getitem__(self, index):
            return torch.tensor(float(index + 1))

    class ToyModel(torch.nn.Module):
        def __init__(self, fail_after=None):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.fail_after = fail_after
            self.seen = []

        def forward(self, value):
            self.seen.append(int(value.item()))
            if self.fail_after is not None and len(self.seen) > self.fail_after:
                raise RuntimeError("simulated preemption")
            return (self.weight - value).square()

    class ToyLogger:
        def __init__(self, output_path):
            self.output_path = str(output_path)
            self.num_steps = 0

        def save_model(self, accelerator, model, file_name):
            accelerator.wait_for_everyone()

        def on_step_end(self, accelerator, model, save_steps, **kwargs):
            self.num_steps += 1
            if save_steps is not None and self.num_steps % save_steps == 0:
                self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

        def on_epoch_end(self, accelerator, model, epoch_id):
            self.save_model(accelerator, model, f"epoch-{epoch_id}.safetensors")

        def on_training_end(self, accelerator, model, save_steps):
            pass

    def build(output_path, fail_after=None):
        set_seed(42)
        accelerator = Accelerator(
            cpu=True,
            dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=42),
        )
        dataset = ToyDataset()
        model = ToyModel(fail_after=fail_after)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
        generator = torch.Generator().manual_seed(42)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            shuffle=True,
            collate_fn=operator.itemgetter(0),
            num_workers=0,
            generator=generator,
        )
        model, optimizer, dataloader, scheduler = accelerator.prepare(
            model, optimizer, dataloader, scheduler
        )
        return (
            accelerator,
            dataset,
            model,
            ToyLogger(output_path),
            optimizer,
            scheduler,
            dataloader,
        )

    def invoke(parts):
        accelerator, dataset, model, logger, optimizer, scheduler, dataloader = parts
        run(
            accelerator,
            dataset,
            model,
            logger,
            0.01,
            0.01,
            optimizer,
            scheduler,
            dataloader,
            2,
            1,
            42,
        )
        return accelerator.unwrap_model(model)

    monkeypatch.setenv("THINKGEN_RESUME_MODE", "off")
    reference = invoke(build(tmp_path / "reference"))

    resume_output = tmp_path / "resume"
    monkeypatch.setenv("THINKGEN_RESUME_MODE", "bitexact")
    interrupted_parts = build(resume_output, fail_after=2)
    with pytest.raises(RuntimeError, match="simulated preemption"):
        invoke(interrupted_parts)
    accelerator_model = interrupted_parts[0].unwrap_model(interrupted_parts[2])
    committed_ids = accelerator_model.seen[:2]
    assert sorted(path.name for path in (resume_output / "accelerate_checkpoints").iterdir()) == [
        "latest_checkpoint.json",
        "step-2",
    ]

    resumed = invoke(build(resume_output))
    assert resumed.seen == reference.seen[2:]
    assert not set(resumed.seen) & set(committed_ids)
    assert torch.equal(resumed.weight.detach(), reference.weight.detach())
    assert not list((resume_output / "accelerate_checkpoints").glob("*.incomplete"))

    # Changing the run contract must abort before any sample is consumed; it must not
    # silently reset to step zero or reinterpret the old checkpoint.
    monkeypatch.setenv("THINKGEN_SEED", "43")
    incompatible = build(resume_output)
    with pytest.raises(RuntimeError, match="run contract changed"):
        invoke(incompatible)
    assert not incompatible[0].unwrap_model(incompatible[2]).seen


def test_train_script_uses_seedable_sampler_for_resume_correctness() -> None:
    """The Accelerator MUST set use_seedable_sampler=True, else preemption resume
    re-shuffles the epoch (load_state restores the RNG the default sampler draws from)
    and skip_first_batches lands on the wrong batches -> repeated + never-seen samples.
    Verified empirically against accelerate 1.14.0; this locks it against regression.
    """
    src = (_ROOT / "scripts" / "train" / "train_vlm_cond.py").read_text()
    assert "use_seedable_sampler=True" in src, (
        "train_vlm_cond.py must build the Accelerator with "
        "dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True) so "
        "skip_first_batches resumes the exact same sample order after a preemption"
    )


def test_stock_wan_entrypoint_patch_enables_seedable_sampler() -> None:
    assert "use_seedable_sampler=True" in _mod.ACCELERATOR_REPLACEMENT
    assert "data_seed=int(" in _mod.ACCELERATOR_REPLACEMENT
    assert 'os.environ.get("THINKGEN_DATA_SEED"' in _mod.ACCELERATOR_REPLACEMENT
    assert _mod.SEEDABLE_MARKER in _mod.ACCELERATOR_REPLACEMENT


@pytest.mark.parametrize(
    "manifest_name",
    [
        "job-vram-probe.yaml",
        "job-wan-ti2v-5b-baseline.yaml",
        "job-wan-ti2v-5b-lora.yaml",
        "job-wan-ti2v-5b-test.yaml",
    ],
)
def test_embedded_k8s_patch_is_exactly_canonical(manifest_name: str) -> None:
    src = (_ROOT / "k8s" / manifest_name).read_text()
    match = re.search(
        r'echo "([A-Za-z0-9+/=]+)" \| base64 -d > /tmp/clean_resume_patch\.py',
        src,
    )
    assert match is not None
    assert base64.b64decode(match.group(1), validate=True) == _PATCH.read_bytes()


def test_launcher_rejects_lora_resume_for_full_ft() -> None:
    launcher = _ROOT / "scripts" / "train" / "launch_vlm_cond.sh"
    r = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "full",
            "--train-mode",
            "full",
            "--resume-mode",
            "lora",
            "--no-stage",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0  # guard fires before staging/kubectl
    assert "LoRA-only" in (r.stderr + r.stdout)


def test_launcher_rejects_unknown_resume_mode() -> None:
    launcher = _ROOT / "scripts" / "train" / "launch_vlm_cond.sh"
    r = subprocess.run(
        ["bash", str(launcher), "--train-mode", "lora", "--resume-mode", "bogus", "--no-stage"],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    assert "resume-mode must be" in (r.stderr + r.stdout)
