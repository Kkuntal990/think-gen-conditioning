#!/usr/bin/env python
"""Phase-1 extraction: matched blind/oracle hidden-state caches for the presence probe.

This is the hard prerequisite for ``docs/hidden-state-probe-prereg.md``. The completed
plan-text runs saved only decoded text — no hidden states, no token IDs — and re-tokenizing
that text is demonstrably lossy, so both arms must be re-extracted.

Two stages per clip:

1. **Sample** a fresh roll with vLLM at the exact config of the completed runs, using a
   per-request seed derived from the clip path. Greedy is rejected: Qwen3-Thinking
   recommends against it and its repetition-loop rate would differ *between arms* (the
   oracle reads an answer off image 2, the blind must derive one), which is a differential
   artifact strictly worse than sampling noise.
2. **Recompute** hidden states by teacher-forcing those exact token IDs through HF with
   ``output_hidden_states=True``, keeping only the generated span.

**IMAGE tokens never enter the per-token store.** The oracle is shown the true final frame
as image 2, and ``hidden_states[0]`` is literally ``inputs_embeds`` — storing image
positions would let Test A pass by reading its own input back. Their per-image context
means are stored separately and quarantined.

Matching is structural, not documented: this script exposes no sampling, tap, dtype or
budget flags. The only arm-varying input is ``--arm``, indexing the frozen ``ARM_TABLE``.

Usage:
    python extract_plan_hidden.py --arm blind --metadata-csv ... --base-path ... \\
        --out-root ... --gpu-product NVIDIA-RTX-A6000 [--shard-index 0 --num-shards 4]
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from think_gen import planprobe as C  # noqa: E402
from think_gen.planprobe.parity import (  # noqa: E402
    ARM_TABLE,
    IMG_QUARANTINE,
    assert_prompt_clause_parity,
    build_manifest,
    clip_seed,
)
from think_gen.planprobe.represent import locate_answer_span  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CSV_VIDEO, CSV_PROMPT = "video", "prompt"

# Minimum fraction of clips that must emit </think>. The completed text runs were
# 500/500 closed; anything far below that means the generation config drifted.
MIN_CLOSED_FRAC = 0.90


def parse_args() -> argparse.Namespace:
    """Parse CLI args.

    Deliberately minimal: every knob that must match across arms is frozen in
    ``planprobe`` constants and the ``ARM_TABLE``, so it cannot drift per-invocation.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=sorted(ARM_TABLE))
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--base-path", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--plan-text-root", type=Path, default=None)
    p.add_argument("--gpu-product", default="")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--vllm-gpu-mem", type=float, default=0.55)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run-manifest", action="store_true", help="emit manifest, no GPU")
    p.add_argument("--smoke-largest-frames", type=int, default=0)
    p.add_argument(
        "--unsafe-override",
        action="append",
        default=[],
        metavar="K=V",
        help="POISONS parity_hash so arms refuse to join. Never use for a real run.",
    )
    return p.parse_args()


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read the bench metadata CSV.

    ~5% of VBVR prompts contain embedded newlines, so this must use a real CSV reader.

    Args:
        csv_path: Path to ``video,prompt`` CSV.

    Returns:
        List of row dicts.
    """
    csv.field_size_limit(10**9)
    with csv_path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def lib_versions() -> dict[str, str]:
    """Collect pinned library versions for the parity hash."""
    out: dict[str, str] = {}
    for mod in ("torch", "transformers", "vllm"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - absent on the manifest-only path
            out[mod] = "absent"
    return out


def out_path(out_root: Path, arm: str, video_rel: str) -> Path:
    """Per-clip cache path mirroring the bench layout."""
    return out_root / arm / Path(video_rel).with_suffix(".pt")


def _parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """Parse ``K=V`` override pairs."""
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--unsafe-override expects K=V, got {pair!r}")
        k, v = pair.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _resolve_ids(processor: Any) -> tuple[int, int]:
    """Resolve ``</think>`` and the image-pad token ids from the processor.

    Args:
        processor: Loaded ``AutoProcessor``.

    Returns:
        ``(think_close_id, image_token_id)``.
    """
    tok = processor.tokenizer
    think_close = tok.convert_tokens_to_ids("</think>")
    if think_close is None or think_close < 0:
        think_close = C.THINK_CLOSE_ID
    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is None:
        image_token_id = tok.convert_tokens_to_ids("<|image_pad|>")
    return int(think_close), int(image_token_id)


def phase_generate(
    arm: str,
    rows: list[dict[str, str]],
    base_path: Path,
    roll_path: Path,
    batch: int,
    vllm_gpu_mem: float,
    max_model_len: int,
) -> int:
    """Phase 1 — sample a fresh roll with vLLM and persist the exact token IDs.

    vLLM is torn down before any HF model loads. Holding both on one 48 GB A6000 needs
    ~24 GB of vLLM arena plus ~16 GB of HF weights plus activations for a 3000-token
    two-image forward, which is fragile even when it schedules. Two sequential phases also
    make the pass resumable at the phase boundary.

    Args:
        arm: Arm name.
        rows: Metadata rows for this shard.
        base_path: Bench root.
        roll_path: JSONL sidecar receiving ``{video, gen_ids, text, finish_reason, seed}``.
        batch: vLLM batch size.
        vllm_gpu_mem: vLLM GPU memory fraction.
        max_model_len: vLLM context length.

    Returns:
        Number of clips rolled.
    """
    import torch
    from extract_vlm_features_vllm import _QWEN_BRIDGE, build_llm_and_sampling
    from generate_plan_text import _safe_frames
    from transformers import AutoProcessor

    from think_gen.conditioning import PromptVariant, build_messages

    spec = ARM_TABLE[arm]
    variant = PromptVariant(spec.prompt_variant)
    processor = AutoProcessor.from_pretrained(C.QWEN_MODEL_ID, revision=C.QWEN_REVISION)

    done: set[str] = set()
    if roll_path.exists():
        for line in roll_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["video"])
        logger.info("resuming roll: %d already sampled", len(done))

    # THE THINKING BUDGET IS LOAD-BEARING AND MUST NOT BE HAND-ROLLED.
    # A first attempt built SamplingParams directly and silently omitted the budget: Qwen3
    # -Thinking then reasoned until it hit max_tokens, never emitted </think>, and 69% of
    # clips had no committed answer to pool — while the parity hash still claimed
    # thinking_budget=512. build_llm_and_sampling() handles the three known vLLM API shapes
    # and RAISES when the budget cannot be wired, precisely so a bounded-looking-but-unbounded
    # cache is impossible. Reuse it rather than reimplementing it.
    ns = SimpleNamespace(
        model_id=C.QWEN_MODEL_ID,
        vllm_gpu_mem=vllm_gpu_mem,
        vllm_max_model_len=max_model_len,
        vllm_max_num_seqs=batch,
        num_input_frames=spec.num_input_frames,
        dtype=C.DTYPE,
        temperature=C.TEMPERATURE,
        top_p=C.TOP_P,
        top_k=C.TOP_K,
        max_new_tokens=C.MAX_NEW_TOKENS,
        seed=0,  # overridden per clip below
        thinking_budget=C.THINKING_BUDGET,
        reasoning_parser=C.REASONING_PARSER,
        reasoning_end_str=_QWEN_BRIDGE,
    )
    llm, base_sampling, budgeted = build_llm_and_sampling(ns)
    if not budgeted:
        raise SystemExit(
            f"thinking_budget={C.THINKING_BUDGET} was requested but could not be wired; "
            "refusing to extract an unbounded cache that the manifest would misdescribe."
        )
    logger.info("thinking budget wired: %d tokens", C.THINKING_BUDGET)
    n = 0
    roll_path.parent.mkdir(parents=True, exist_ok=True)
    with roll_path.open("a") as sink:
        for start in range(0, len(rows), batch):
            payload, kept = [], []
            for row in rows[start : start + batch]:
                if row[CSV_VIDEO] in done:
                    continue
                imgs = _safe_frames(
                    base_path, row[CSV_VIDEO], C.FRAME_MAX_SIDE, spec.num_input_frames
                )
                if imgs is None:
                    continue
                messages = build_messages(row[CSV_PROMPT], imgs, variant)
                prompt_str = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                payload.append({"prompt": prompt_str, "multi_modal_data": {"image": imgs}})
                kept.append(row)
            if not payload:
                continue
            # Per-clip seed by cloning the budgeted params, so the thinking budget and every
            # other sampling field are carried over verbatim. Rebuilding SamplingParams here
            # is what dropped the budget the first time.
            sampling = []
            for r in kept:
                sp = copy.deepcopy(base_sampling)
                sp.seed = clip_seed(r[CSV_VIDEO], spec.seed_salt)
                sampling.append(sp)
            for row, out in zip(kept, llm.generate(payload, sampling, use_tqdm=False)):
                sink.write(
                    json.dumps(
                        {
                            "video": row[CSV_VIDEO],
                            "prompt": row[CSV_PROMPT],
                            "gen_ids": list(out.outputs[0].token_ids),
                            "text": out.outputs[0].text,
                            "finish_reason": out.outputs[0].finish_reason,
                            "seed": clip_seed(row[CSV_VIDEO], spec.seed_salt),
                        }
                    )
                    + "\n"
                )
                n += 1
            sink.flush()
            logger.info("arm=%s rolled=%d/%d", arm, n + len(done), len(rows))

    del llm
    torch.cuda.empty_cache()
    logger.info("vLLM torn down; GPU freed for the recompute phase")

    # CLOSURE GATE. A clip with no </think> has no committed answer, so it contributes no
    # features. The completed text runs were 500/500 closed, so a low rate here means the
    # generation config drifted (this fired at 43% when the thinking budget was silently
    # dropped, after a full hour of GPU). Fail at the END of phase 1 rather than letting the
    # recompute burn another 30 minutes producing an unusable cache.
    closed = total = 0
    hit_cap = 0
    for line in roll_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        total += 1
        if "</think>" in rec.get("text", ""):
            closed += 1
        if len(rec.get("gen_ids", [])) >= C.MAX_NEW_TOKENS:
            hit_cap += 1
    frac = (closed / total) if total else 0.0
    logger.info(
        "closure gate: %d/%d closed (%.1f%%), %d hit the %d-token cap",
        closed,
        total,
        100 * frac,
        hit_cap,
        C.MAX_NEW_TOKENS,
    )
    if total and frac < MIN_CLOSED_FRAC:
        raise SystemExit(
            f"CLOSURE GATE FAILED: only {frac:.1%} of clips emitted </think> "
            f"(need >= {MIN_CLOSED_FRAC:.0%}). {hit_cap}/{total} hit the token cap, which "
            "means the thinking budget is not taking effect. Do NOT use this cache."
        )
    return n


def phase_recompute(
    arm: str,
    base_path: Path,
    out_root: Path,
    roll_path: Path,
    manifest_dict: dict[str, Any],
    overwrite: bool,
) -> tuple[int, int]:
    """Phase 2 — teacher-force the sampled IDs through HF and store hidden states.

    Only the **generated** span is kept. Image positions live inside the prompt span and are
    therefore structurally excluded: ``hidden_states[0]`` is ``inputs_embeds``, so storing
    image tokens would let the oracle arm pass Test A by reading back the final frame it was
    shown. Their per-image context means are stored separately and quarantined.

    Args:
        arm: Arm name.
        base_path: Bench root.
        out_root: Cache root.
        roll_path: JSONL sidecar written by :func:`phase_generate`.
        manifest_dict: Parity manifest stamped into every record.
        overwrite: Recompute clips that already have a cache file.

    Returns:
        ``(n_written, n_failed)``.
    """
    import numpy as np
    import torch
    from generate_plan_text import _safe_frames
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from think_gen.conditioning import PromptVariant, build_messages

    spec = ARM_TABLE[arm]
    variant = PromptVariant(spec.prompt_variant)
    quarantine = IMG_QUARANTINE.get(arm, [])

    processor = AutoProcessor.from_pretrained(C.QWEN_MODEL_ID, revision=C.QWEN_REVISION)
    tok = processor.tokenizer
    think_close, image_token_id = _resolve_ids(processor)

    hf = AutoModelForImageTextToText.from_pretrained(
        C.QWEN_MODEL_ID, revision=C.QWEN_REVISION, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    n_layers = hf.config.text_config.num_hidden_layers
    taps = [t for t in C.TAP_LAYERS if t <= n_layers]
    if len(taps) != C.N_TAPS:
        raise SystemExit(f"tap policy resolved to {taps} on a {n_layers}-layer model")

    n_written = n_failed = 0
    for line in roll_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        dest = out_path(out_root, arm, rec["video"])
        if dest.exists() and not overwrite:
            continue
        imgs = _safe_frames(base_path, rec["video"], C.FRAME_MAX_SIDE, spec.num_input_frames)
        if imgs is None:
            n_failed += 1
            continue
        gen_ids = list(rec["gen_ids"])
        messages = build_messages(rec["prompt"], imgs, variant)
        prompt_str = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = processor(text=[prompt_str], images=imgs, return_tensors="pt").to("cuda")
        prompt_ids = enc["input_ids"][0].tolist()
        full = torch.tensor([prompt_ids + gen_ids], device="cuda")
        enc2 = {k: v for k, v in enc.items() if k != "input_ids"}
        enc2["input_ids"] = full
        if "attention_mask" in enc2:
            enc2["attention_mask"] = torch.ones_like(full)

        try:
            with torch.no_grad():
                hs = hf(**enc2, output_hidden_states=True, use_cache=False).hidden_states
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            logger.warning("OOM on %s (%d tokens) — skipped", rec["video"], full.shape[1])
            n_failed += 1
            continue

        p_len = len(prompt_ids)
        gen_hidden = torch.stack([hs[t][0, p_len:, :] for t in taps]).to(torch.bfloat16).cpu()

        img_mask = torch.tensor(prompt_ids) == image_token_id
        img_means = None
        if bool(img_mask.any()):
            idx = torch.nonzero(img_mask).flatten().tolist()
            img_means = (
                torch.stack([hs[t][0, idx, :].mean(0) for t in taps]).to(torch.bfloat16).cpu()
            )
        del hs
        torch.cuda.empty_cache()

        span = locate_answer_span(
            gen_ids,
            think_close_id=think_close,
            special_ids=tok.all_special_ids,
            hit_gen_cap=len(gen_ids) >= C.MAX_NEW_TOKENS,
            answer_text=rec["text"],
        )
        span_kind = np.zeros(len(gen_ids), dtype=np.int8)
        if span.closed:
            span_kind[span.start : span.end] = 1
            span_kind[span.end :] = 2

        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "gen_hidden": gen_hidden,
                "gen_ids": np.asarray(gen_ids, dtype=np.int32),
                "prompt_ids": np.asarray(prompt_ids, dtype=np.int32),
                "span_kind": span_kind,
                "answer_span": span.to_dict(),
                "img_means": img_means,
                "img_means_quarantine": quarantine,
                "n_image_tokens": int(img_mask.sum()),
                "answer_text": rec["text"],
                "finish_reason": rec["finish_reason"],
                "seed_used": rec["seed"],
                "arm": arm,
                "tap_layers": taps,
                "d_model": int(gen_hidden.shape[-1]),
                **manifest_dict,
            },
            dest,
        )
        n_written += 1
        if n_written % 20 == 0:
            logger.info("arm=%s recomputed=%d failed=%d", arm, n_written, n_failed)
    return n_written, n_failed


def main() -> None:
    """Extract one arm's hidden-state cache."""
    args = parse_args()
    assert_prompt_clause_parity()

    overrides = _parse_overrides(args.unsafe_override)
    if overrides:
        logger.warning("UNSAFE OVERRIDES %s — this cache will REFUSE to join other arms", overrides)
    manifest = build_manifest(
        args.arm,
        args.gpu_product,
        lib_versions(),
        overrides=overrides,
        runtime={
            "batch": args.batch,
            "max_model_len": args.max_model_len,
            "vllm_gpu_mem": args.vllm_gpu_mem,
        },
    )
    logger.info(
        "arm=%s parity_hash=%s arm_hash=%s", args.arm, manifest.parity_hash, manifest.arm_hash
    )

    args.out_root.mkdir(parents=True, exist_ok=True)
    man_path = args.out_root / f"manifest-{args.arm}-{args.shard_index}.json"
    man_path.write_text(json.dumps(manifest.to_dict(), indent=2))
    if args.dry_run_manifest:
        logger.info("DRY RUN — manifest at %s; no GPU used", man_path)
        return

    rows = read_rows(args.metadata_csv)
    if args.num_shards > 1:
        rows = rows[args.shard_index :: args.num_shards]
    if args.limit:
        rows = rows[: args.limit]
    logger.info(
        "arm=%s shard=%d/%d rows=%d", args.arm, args.shard_index, args.num_shards, len(rows)
    )

    # Two sequential GPU phases. vLLM is destroyed before HF loads: co-residency needs
    # ~24 GB of vLLM arena plus ~16 GB of HF weights plus activations on a 48 GB card, which
    # is fragile even when it schedules. The JSONL sidecar also makes the pass resumable at
    # the phase boundary — a preempted recompute does not re-sample.
    roll_path = args.out_root / f"roll-{args.arm}-{args.shard_index}.jsonl"
    logger.info("--- phase 1/2: sampling roll -> %s ---", roll_path)
    n_rolled = phase_generate(
        args.arm,
        rows,
        args.base_path,
        roll_path,
        args.batch,
        args.vllm_gpu_mem,
        args.max_model_len,
    )
    logger.info("--- phase 2/2: hidden-state recompute (HF, vLLM released) ---")
    n_written, n_failed = phase_recompute(
        args.arm,
        args.base_path,
        args.out_root,
        roll_path,
        manifest.to_dict(),
        args.overwrite,
    )
    logger.info(
        "=== PLANPROBE_EXTRACT_DONE arm=%s rolled=%d written=%d failed=%d ===",
        args.arm,
        n_rolled,
        n_written,
        n_failed,
    )
    if n_failed:
        raise SystemExit(f"{n_failed} clips failed extraction")


if __name__ == "__main__":
    main()
