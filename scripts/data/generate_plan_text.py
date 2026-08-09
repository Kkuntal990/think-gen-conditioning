#!/usr/bin/env python
"""Generate VLM plan TEXT for the VBVR training set (the text-conditioning arm).

Why text (not hidden states). The answer-text solve-rate test (2026-07-29) showed the
frozen VLM's *generated answer* correctly and clip-specifically describes the final
scene — final-frame retrieval at 168x chance (top-1 0.336 vs 0.002) and 0.746 on a
both-frames VLM judge over 500 bench clips. Its *hidden states*, by contrast, have never
yielded a decodable signal (the surplus test voided itself; every earlier probe read
NO_SIGNAL). So the text is the one PROVEN channel, and this script materializes it for
all ~100k training clips so a WAN run can be conditioned on it.

What it produces, per clip: the committed answer (post-``</think>``) plus the compressed
final-state ``caption`` slot, keyed by the clip's ``video`` path so it joins straight onto
``metadata.csv``. Hidden states are NOT computed or stored (that is the whole point) —
output is ~KB/clip instead of the ~91 MB/clip activation caches.

Generation parity: reuses ``extract_vlm_features_vllm.build_llm_and_sampling`` (the
thinking-budget wiring that has to try three vLLM API shapes and RAISES rather than
silently no-op) and ``think_gen.conditioning.build_messages``, so the text distribution
matches the solve-rate run that validated it. Sampling defaults mirror it exactly
(temp 0.6 / top_p 0.95 / top_k 20 / thinking budget 512).

Scale: ~2.2 generations/s/GPU measured on an H100 => ~99,958 clips is ~12.5 GPU-hours.
Shard it (``--num-shards``/``--shard-index``, or an Indexed k8s Job) and it is ~1.6 h
across 8 GPUs. Resumable: each shard appends JSONL and skips clips already written, so a
preempted pod restarts where it stopped.

Reads ``metadata.csv`` with a REAL csv parser: ~5% of VBVR prompts contain embedded
newlines, so the file has multi-line quoted fields and line-based tools corrupt it.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # so `import extract_vlm_features_vllm` (same dir) resolves

from extract_vlm_features_vllm import _QWEN_BRIDGE, build_llm_and_sampling  # noqa: E402

from think_gen.conditioning import (  # noqa: E402
    PromptVariant,
    answer_after_think,
    build_messages,
    final_state_caption,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CSV_VIDEO = "video"
CSV_PROMPT = "prompt"


def parse_args() -> argparse.Namespace:
    """Parse CLI args (generation knobs mirror the validated solve-rate run)."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata-csv", required=True, help="video,prompt CSV (real parser used)")
    p.add_argument("--base-path", required=True, help="root the CSV's video paths are relative to")
    p.add_argument("--out", required=True, help="output dir; one JSONL per shard")
    p.add_argument("--prompt-variant", default="endstate", choices=[v.value for v in PromptVariant])
    p.add_argument("--limit", type=int, default=0, help="cap rows (0=all), applied BEFORE sharding")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true", help="ignore existing rows, rewrite shard")
    p.add_argument("--decode-workers", type=int, default=16, help="threads decoding first frames")
    p.add_argument("--frame-max-side", type=int, default=0, help="0 = native res (no resize)")
    # model / vLLM (must match the extractor for text-distribution parity)
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Thinking")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=3072)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thinking-budget", type=int, default=512)
    p.add_argument("--reasoning-parser", default="qwen3")
    p.add_argument("--reasoning-end-str", default=_QWEN_BRIDGE)
    p.add_argument("--tensor-parallel", type=int, default=1)
    p.add_argument("--vllm-gpu-mem", type=float, default=0.80)
    p.add_argument("--vllm-max-model-len", type=int, default=8192)
    p.add_argument("--vllm-max-num-seqs", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=32, help="clips per generate() call")
    # build_llm_and_sampling reads this to size limit_mm_per_prompt; 1 frame here.
    p.add_argument(
        "--num-input-frames",
        type=int,
        default=1,
        help="Frames fed to the VLM. 1 = first frame only (deployable variants). 2 = "
        "[first, final], required by the two-frame CEILING variants endstate_oracle / "
        "diff_ceiling, which SEE THE FUTURE and are not deployable at generation time.",
    )
    return p.parse_args()


def load_rows(path: Path, limit: int) -> list[dict[str, str]]:
    """Read the video,prompt CSV with a real parser (multi-line quoted prompts).

    Args:
        path: Path to ``metadata.csv``.
        limit: Cap the number of rows (0 = all), applied before sharding.

    Returns:
        Row dicts with non-empty ``video`` and ``prompt``.
    """
    rows: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            video, prompt = (r.get(CSV_VIDEO) or "").strip(), (r.get(CSV_PROMPT) or "").strip()
            if video and prompt:
                rows.append({CSV_VIDEO: video, CSV_PROMPT: prompt})
            if limit and len(rows) >= limit:
                break
    return rows


def _shrink(img: "Any", max_side: int) -> "Any":
    """Downscale a PIL image in place-ish so its longest side is at most ``max_side``."""
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))))
    return img


def load_frames(base_path: Path, video: str, max_side: int, n_frames: int = 1) -> list["Any"]:
    """Decode ``n_frames`` uniformly-spaced frames of a clip as PIL RGB images.

    ``n_frames == 1`` returns just frame 0 (the deployable single-frame variants).
    ``n_frames == 2`` returns ``[first, final]`` — what the two-frame CEILING variants
    (``ENDSTATE_ORACLE``, ``DIFF_CEILING``) expect, in that order. Larger values sample
    uniformly and always include the first and last frame.

    Random access needs a frame count, and ``count_frames`` is unreliable for some of the
    VBVR mp4s, so a sequential pass is used as a fallback.

    Args:
        base_path: Root the video path is relative to.
        video: Relative path to ``ground_truth.mp4``.
        max_side: If > 0, downscale so the longest side is at most this.
        n_frames: How many frames to return.

    Returns:
        A list of ``n_frames`` PIL RGB images in temporal order (shorter only if the clip
        has fewer frames than requested).
    """
    import imageio.v2 as imageio
    from PIL import Image

    reader = imageio.get_reader(str(base_path / video), "ffmpeg")
    try:
        if n_frames <= 1:
            raw = [reader.get_data(0)]
        else:
            try:
                total = int(reader.count_frames())
            except Exception:  # noqa: BLE001 - some mp4s report no frame count
                total = 0
            if total > 0:
                idx = sorted({round(i * (total - 1) / (n_frames - 1)) for i in range(n_frames)})
                raw = [reader.get_data(i) for i in idx]
            else:  # fallback: one sequential pass, keep first + last (+ evenly spaced)
                buf = list(reader)
                if not buf:
                    raise ValueError("no decodable frames")
                idx = sorted({round(i * (len(buf) - 1) / (n_frames - 1)) for i in range(n_frames)})
                raw = [buf[i] for i in idx]
    finally:
        reader.close()
    return [_shrink(Image.fromarray(f).convert("RGB"), max_side) for f in raw]


def load_first_frame(base_path: Path, video: str, max_side: int) -> "Any":
    """Decode frame 0 of a clip as a PIL RGB image (thin wrapper over :func:`load_frames`)."""
    return load_frames(base_path, video, max_side, 1)[0]


def done_keys(shard_path: Path) -> set[str]:
    """Collect the ``video`` keys already written to a shard (resume support).

    A truncated final line (pod killed mid-write) is tolerated and skipped, so the row
    is simply regenerated rather than poisoning the resume set.

    Args:
        shard_path: The shard's JSONL path.

    Returns:
        Set of ``video`` values already present.
    """
    if not shard_path.is_file():
        return set()
    keys: set[str] = set()
    with open(shard_path, encoding="utf-8") as f:
        for line in f:
            try:
                keys.add(json.loads(line)[CSV_VIDEO])
            except Exception:  # noqa: BLE001 - a partial trailing line is expected
                continue
    return keys


def main() -> None:
    """Generate plan text for this shard, appending resumably to its JSONL."""
    args = parse_args()
    variant = PromptVariant(args.prompt_variant)
    base_path, out_dir = Path(args.base_path), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"shard-{args.shard_index:03d}-of-{args.num_shards:03d}.jsonl"

    rows = load_rows(Path(args.metadata_csv), args.limit)
    mine = rows[args.shard_index :: args.num_shards]
    already = set() if args.overwrite else done_keys(shard_path)
    todo = [r for r in mine if r[CSV_VIDEO] not in already]
    logger.info(
        "variant=%s shard %d/%d: %d rows total, %d mine, %d already done, %d to do -> %s",
        variant.value,
        args.shard_index,
        args.num_shards,
        len(rows),
        len(mine),
        len(already),
        len(todo),
        shard_path,
    )
    if not todo:
        logger.info("nothing to do; shard complete")
        print(f"=== PLAN_TEXT_SHARD_DONE {shard_path} (0 new) ===", flush=True)
        return

    from transformers import AutoProcessor

    llm, sampling, budgeted = build_llm_and_sampling(args)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    logger.info("vLLM ready (thinking_budget fired=%s)", budgeted)

    mode = "w" if args.overwrite else "a"
    n_written = n_failed = n_unclosed = 0
    t0 = time.time()
    with (
        ThreadPoolExecutor(max_workers=args.decode_workers) as pool,
        open(shard_path, mode, encoding="utf-8") as sink,
    ):
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            # decode this batch's frames in parallel (cephfs latency, not CPU, bound).
            # num_input_frames > 1 pulls [first, final] for the two-frame ceiling variants.
            frames = list(
                pool.map(
                    lambda r: _safe_frames(
                        base_path, r[CSV_VIDEO], args.frame_max_side, args.num_input_frames
                    ),
                    batch,
                )
            )
            payload, kept = [], []
            for row, imgs in zip(batch, frames):
                if imgs is None:
                    n_failed += 1
                    continue
                messages = build_messages(row[CSV_PROMPT], imgs, variant)
                prompt_str = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                payload.append({"prompt": prompt_str, "multi_modal_data": {"image": imgs}})
                kept.append(row)
            if not payload:
                continue

            outs = llm.generate(payload, sampling, use_tqdm=False)
            for row, out in zip(kept, outs):
                raw = out.outputs[0].text
                closed = "</think>" in raw
                answer = answer_after_think(raw)
                # think_chars lets us measure how long the model NATURALLY reasons when the
                # budget is off. With a budget set, the think span is clipped to it, so this
                # is the number that tells us whether a cap was binding.
                cut = raw.rfind("</think>")
                record = {
                    CSV_VIDEO: row[CSV_VIDEO],
                    CSV_PROMPT: row[CSV_PROMPT],
                    "variant": variant.value,
                    "answer_text": answer,
                    "caption": final_state_caption(answer, variant),
                    "answer_closed": closed,
                    "n_gen_tokens": len(out.outputs[0].token_ids),
                    "think_chars": (cut if cut >= 0 else len(raw)),
                    "answer_chars": len(answer),
                }
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_written += 1
                if not closed:
                    n_unclosed += 1
            sink.flush()
            done = start + len(batch)
            rate = n_written / max(1e-6, time.time() - t0)
            eta_min = (len(todo) - done) / max(1e-6, rate) / 60.0
            logger.info(
                "%d/%d written=%d failed=%d unclosed=%d (%.2f gen/s, ETA %.0f min)",
                done,
                len(todo),
                n_written,
                n_failed,
                n_unclosed,
                rate,
                eta_min,
            )

    manifest = out_dir / f"manifest-{args.shard_index:03d}.json"
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(
            {
                "variant": variant.value,
                "model_id": args.model_id,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "n_written": n_written,
                "n_failed": n_failed,
                "n_unclosed": n_unclosed,
                "thinking_budget": args.thinking_budget,
                "budget_fired": bool(budgeted),
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "max_new_tokens": args.max_new_tokens,
                "frame_max_side": args.frame_max_side,
                "metadata_csv": args.metadata_csv,
                "base_path": args.base_path,
            },
            f,
            indent=2,
        )
    logger.info(
        "shard done: written=%d failed=%d unclosed=%d in %.1f min",
        n_written,
        n_failed,
        n_unclosed,
        (time.time() - t0) / 60.0,
    )
    print(f"=== PLAN_TEXT_SHARD_DONE {shard_path} ({n_written} new) ===", flush=True)


def _safe_frames(base_path: Path, video: str, max_side: int, n_frames: int = 1):
    """Decode ``n_frames`` frames, returning None (and warning) on any decode failure.

    A short read is also a failure: the two-frame ceiling variants are only meaningful
    when the FINAL frame is actually present, so silently degrading to one frame would
    turn the oracle into a non-oracle without anyone noticing.
    """
    try:
        frames = load_frames(base_path, video, max_side, n_frames)
    except Exception as exc:  # noqa: BLE001 - a few VBVR mp4s are truncated
        logger.warning("frame decode failed %s: %s", video, exc)
        return None
    if len(frames) < n_frames:
        logger.warning("clip %s yielded %d/%d frames", video, len(frames), n_frames)
        return None
    return frames


if __name__ == "__main__":
    main()
