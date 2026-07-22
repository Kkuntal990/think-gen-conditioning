"""Guards for the consolidated THINKGEN_RESUME_MODE contract + launcher validation.

apply_clean_resume_patch.py is stdlib-only (logging/sys/pathlib), so it loads via
importlib with no heavy deps; we assert its embedded loop supports the 3 resume modes
and dropped the old skip-resume flag. The launcher guard (lora resume is LoRA-only) is
checked by running it and asserting it errors before any staging/kubectl.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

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


def test_train_script_uses_seedable_sampler_for_resume_correctness() -> None:
    """The Accelerator MUST set use_seedable_sampler=True, else preemption resume
    re-shuffles the epoch (load_state restores the RNG the default sampler draws from)
    and skip_first_batches lands on the wrong batches -> repeated + never-seen samples.
    Verified empirically against accelerate 1.14.0; this locks it against regression.
    """
    src = (_ROOT / "scripts" / "train" / "train_vlm_cond.py").read_text()
    assert "DataLoaderConfiguration(use_seedable_sampler=True)" in src, (
        "train_vlm_cond.py must build the Accelerator with "
        "dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True) so "
        "skip_first_batches resumes the exact same sample order after a preemption"
    )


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
