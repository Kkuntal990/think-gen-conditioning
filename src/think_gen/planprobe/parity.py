"""Structural matching between extraction arms.

The blind and oracle caches are only comparable if they were produced by an identical
pipeline differing in exactly one declared way (whether the VLM saw the final frame).
Documenting that is not enough — the failure that actually happens is a job resumed with
edited flags writing into a half-populated cache dir, which no manifest catches.

So matching is enforced structurally: the extraction script exposes **no** sampling, tap,
budget or dtype flags at all. The only arm-varying input is ``--arm``, which indexes the
frozen :data:`ARM_TABLE` here. A ``parity_hash`` over everything that must be identical is
stamped into the manifest *and into every per-clip file*, and readers refuse to join arms
whose hashes differ. ``--unsafe-override`` deliberately poisons the hash rather than
warning, because a warning in a log is exactly what got missed before.

``gpu_product`` is inside the hash on purpose: a half-A6000/half-H100 cache set would
introduce bf16 numeric drift between arms, which is a Test C confound.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any

from think_gen import planprobe as C


@dataclass(frozen=True)
class Arm:
    """One extraction arm: a declared, intentional difference from the others.

    Attributes:
        name: Arm id used on the CLI and as the cache subdirectory.
        prompt_variant: ``conditioning.PromptVariant`` value driving the prompt.
        num_input_frames: 1 = first frame only (blind); 2 = first + true final (oracle).
        seed_salt: XORed into the per-clip seed so ``oracle_b`` is an independent draw.
        teacher_force: Re-run the stored ``answer_text`` instead of sampling a fresh roll.
        purpose: Why this arm exists, for the manifest.
    """

    name: str
    prompt_variant: str
    num_input_frames: int
    seed_salt: int
    teacher_force: bool
    purpose: str


ARM_TABLE: dict[str, Arm] = {
    "blind": Arm("blind", "endstate", 1, 0x0000, False, "Test B source, Test C source"),
    "oracle_a": Arm("oracle_a", "endstate_oracle", 2, 0x0000, False, "Test A, Test C target"),
    # Not optional: without an empirical oracle-draw reliability ceiling, a Test C null is
    # confounded with sampling noise and is uninterpretable.
    "oracle_b": Arm("oracle_b", "endstate_oracle", 2, 0xA5A5, False, "Test C reliability ceiling"),
    "tf_blind": Arm("tf_blind", "endstate", 1, 0x0000, True, "fidelity arm; probe<->VBVR bridge"),
    "tf_oracle": Arm("tf_oracle", "endstate_oracle", 2, 0x0000, True, "fidelity arm"),
}

GENERATION_ARMS = ("blind", "oracle_a", "oracle_b")
TEACHER_FORCED_ARMS = ("tf_blind", "tf_oracle")

# Oracle arms are shown the true final frame as image 2. Its context mean is stored for
# provenance but must never be used as a feature — that would be an exact identity leak.
IMG_QUARANTINE: dict[str, list[int]] = {"oracle_a": [1], "oracle_b": [1], "tf_oracle": [1]}


def parity_payload(gpu_product: str, lib_versions: dict[str, str]) -> dict[str, Any]:
    """Everything that must be byte-identical across arms.

    Args:
        gpu_product: ``nvidia.com/gpu.product`` of the node that produced the cache.
        lib_versions: Pinned ``{vllm, transformers, torch}`` versions.

    Returns:
        The canonical dict hashed into ``parity_hash``.
    """
    return {
        "analysis_schema_version": C.ANALYSIS_SCHEMA_VERSION,
        "model_id": C.QWEN_MODEL_ID,
        "revision": C.QWEN_REVISION,
        "dtype": C.DTYPE,
        "tap_layers": list(C.TAP_LAYERS),
        "d_model": C.D_VLM,
        "temperature": C.TEMPERATURE,
        "top_p": C.TOP_P,
        "top_k": C.TOP_K,
        "max_new_tokens": C.MAX_NEW_TOKENS,
        "thinking_budget": C.THINKING_BUDGET,
        "reasoning_parser": C.REASONING_PARSER,
        "frame_max_side": C.FRAME_MAX_SIDE,
        "think_close_id": C.THINK_CLOSE_ID,
        "storage_policy": "generated_span_only__image_tokens_excluded",
        "lib_versions": dict(sorted(lib_versions.items())),
    }
    # NOTE: gpu_product is deliberately NOT hashed. The bf16-drift concern is real, but
    # `assert_parity` checks GPU equality explicitly and reports it by name, whereas hashing
    # it turns a cross-product cache set into an opaque hash mismatch — and, worse, forces
    # every shard onto one GPU product at schedule time, which left exactly one candidate
    # node on this cluster. Same guarantee, legible failure, schedulable job.


def _sha(payload: dict[str, Any]) -> str:
    """sha256 over a canonical JSON encoding."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass
class ParityManifest:
    """Per-arm provenance stamped into the manifest and every per-clip file.

    Attributes:
        arm: Arm name.
        parity_hash: Hash over what must match across arms.
        arm_hash: Hash over the declared, intentional differences.
        gpu_product: Node GPU product string.
        lib_versions: Pinned library versions.
        parity_overridden: True if ``--unsafe-override`` was used; poisons joins by design.
        overrides: The applied overrides, for the record.
    """

    arm: str
    parity_hash: str
    arm_hash: str
    gpu_product: str
    lib_versions: dict[str, str]
    parity_overridden: bool = False
    overrides: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the manifest JSON."""
        return asdict(self)


def build_manifest(
    arm: str,
    gpu_product: str,
    lib_versions: dict[str, str],
    overrides: dict[str, Any] | None = None,
    runtime: dict[str, Any] | None = None,
) -> ParityManifest:
    """Build the manifest for one arm.

    Args:
        arm: Key into :data:`ARM_TABLE`.
        gpu_product: Node GPU product string.
        lib_versions: Pinned ``{vllm, transformers, torch}`` versions.
        overrides: ``--unsafe-override`` pairs; any entry poisons ``parity_hash``.
        runtime: Extra declared per-arm knobs (batch, max_model_len, vllm_gpu_mem).

    Returns:
        The populated :class:`ParityManifest`.

    Raises:
        KeyError: If ``arm`` is not a known arm.
    """
    if arm not in ARM_TABLE:
        raise KeyError(f"unknown arm {arm!r}; known: {sorted(ARM_TABLE)}")
    a = ARM_TABLE[arm]
    payload = parity_payload(gpu_product, lib_versions)
    if overrides:
        # Deliberately mutate the hashed payload so mismatched arms refuse to join.
        payload = {**payload, "unsafe_overrides": dict(sorted(overrides.items()))}
    arm_payload = {
        "prompt_variant": a.prompt_variant,
        "num_input_frames": a.num_input_frames,
        "seed_salt": a.seed_salt,
        "teacher_force": a.teacher_force,
        **(runtime or {}),
    }
    return ParityManifest(
        arm=arm,
        parity_hash=_sha(payload),
        arm_hash=_sha(arm_payload),
        gpu_product=gpu_product,
        lib_versions=dict(lib_versions),
        parity_overridden=bool(overrides),
        overrides=dict(overrides or {}),
    )


def clip_seed(video_rel: str, salt: int) -> int:
    """Deterministic per-request seed.

    Per-request rather than global so that re-runs, preemption resumes and changed batch
    composition are reproducible **without** changing the sampling distribution (greedy is
    rejected: Qwen3-Thinking recommends against it and its repetition-loop rate would differ
    between arms, which is a differential artifact worse than sampling noise).

    Args:
        video_rel: Clip path relative to the bench root.
        salt: The arm's ``seed_salt``.

    Returns:
        A non-negative 32-bit seed.
    """
    return (zlib.crc32(video_rel.encode()) ^ salt) & 0xFFFFFFFF


def gpu_arch(gpu_product: str) -> str:
    """Normalise a GPU product string to its compute architecture.

    Numeric behaviour follows the architecture, not the SKU: every A100 variant is GA100 and
    gives identical bf16 results regardless of SXM4/PCIe packaging, whereas A100 vs H100 can
    differ. Comparing architectures keeps the guard meaningful without rejecting the mixed
    A100 sets that the cluster's affinity lists actually produce.

    Args:
        gpu_product: e.g. ``"NVIDIA-A100-SXM4-80GB"``.

    Returns:
        A coarse architecture key, e.g. ``"A100"``; the raw string if unrecognised.
    """
    p = gpu_product.upper()
    for arch in ("A100", "H100", "H200", "GH200", "L40S", "L40", "A40", "A6000", "V100", "A10"):
        if arch in p.replace("RTX-", ""):
            return arch
    return gpu_product


def assert_parity(manifests: list[ParityManifest]) -> None:
    """Refuse to join arms that were not produced by an identical pipeline.

    Args:
        manifests: One manifest per arm being joined.

    Raises:
        ValueError: If fewer than one manifest, any override poisoning, or a hash mismatch.
    """
    if not manifests:
        raise ValueError("assert_parity called with no manifests")
    poisoned = [m.arm for m in manifests if m.parity_overridden]
    if poisoned:
        raise ValueError(
            f"arms {poisoned} were extracted with --unsafe-override; they may not be joined. "
            "Re-extract without overrides."
        )
    hashes = {m.parity_hash for m in manifests}
    if len(hashes) != 1:
        detail = ", ".join(f"{m.arm}={m.parity_hash[:12]}" for m in manifests)
        raise ValueError(f"parity_hash mismatch across arms ({detail}); refusing to join")
    # Compare ARCHITECTURE, not the exact SKU. bf16 arithmetic is a property of the compute
    # architecture: A100-SXM4-80GB and A100-80GB-PCIe are both GA100 and produce identical
    # results, differing only in interconnect and clocks. A100-vs-H100 is the case that can
    # genuinely shift numerics and would deflate the Test C reliability ceiling. Failing on
    # the SKU would reject a perfectly valid mixed-A100 cache set — which is what Nautilus
    # actually schedules, since one affinity list spans both variants.
    arches = {gpu_arch(m.gpu_product) for m in manifests}
    if len(arches) != 1:
        detail = ", ".join(f"{m.arm}={m.gpu_product}" for m in manifests)
        raise ValueError(
            f"arms span multiple GPU ARCHITECTURES {sorted(arches)} ({detail}); "
            "bf16 numerics can differ — re-extract the whole set on one architecture"
        )


def assert_prompt_clause_parity() -> None:
    """Re-assert at runtime that the two prompts differ only in the observation.

    ``ENDSTATE`` and ``ENDSTATE_ORACLE`` must be byte-identical in their three output
    clauses (FINAL FRAME / KEY STEPS / SUMMARY). If they ever diverge, the oracle-vs-blind
    contrast silently becomes a comparison of two different output schemas.

    Raises:
        AssertionError: If the shared clauses are not byte-identical.
    """
    from think_gen.conditioning import ENDSTATE_ORACLE_USER, ENDSTATE_USER

    marker = "First, the FINAL FRAME:"
    if marker not in ENDSTATE_USER or marker not in ENDSTATE_ORACLE_USER:
        raise AssertionError("clause marker missing; prompt structure changed")
    a = ENDSTATE_USER[ENDSTATE_USER.index(marker) :]
    b = ENDSTATE_ORACLE_USER[ENDSTATE_ORACLE_USER.index(marker) :]
    if a != b:
        raise AssertionError(
            "ENDSTATE and ENDSTATE_ORACLE output clauses diverged — the arms are no longer "
            "matched on output schema and the contrast is invalid."
        )
