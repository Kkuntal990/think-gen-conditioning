"""Pre-extract + cache frozen-VLM reasoning features for VLM→WAN conditioning.

Approach B (see ``docs/vlm-wan-conditioning-plan.md``) conditions the WAN DiT on
the *continuous hidden states* of a frozen reasoning-VLM. The VLM is frozen, so
we run it **once per clip offline** and cache the activations — keeping the 8B
VLM off the training GPUs entirely (ThinkJEPA does exactly this).

Per VBVR clip this script:
  1. loads the **first frame** (VBVR ``first_frame_path``; falls back to video
     frame 0) — never the final frame (that is the supervision target);
  2. builds the planning prompt (:mod:`think_gen.conditioning`) and lets
     **Qwen3-VL-8B-Thinking** *generate* a ``<think>`` reasoning trace;
  3. **re-encodes** the full ``[system | image | instruction | think]`` sequence
     in one forward pass with ``output_hidden_states=True`` (the clean way to get
     ``[1, seq, 4096]`` per layer — generate-time states are per-step and awkward);
  4. taps the configured decoder layers, tags every token by region, optionally
     pools, and writes a self-describing ``.pt`` cache mirroring the video path.

The cache is keyed by the **relative video path** so training can map each
``metadata.csv`` ``video`` row to its features:
``cache = <out>/<video_path_without_ext>.pt``.

Resumable (skips existing caches) and shardable (``--shard-index/--num-shards``)
for multi-pod fan-out on the cluster.

Example (one A100 pod, one shard of four)::

    python scripts/data/extract_vlm_features.py \\
        --parquet /outputs/vbvr/metadata.parquet \\
        --base-path /outputs/vbvr \\
        --out /outputs/vbvr/vlm_cache/qwen3vl-4b-thinking-planning \\
        --generators G-1_object_trajectory_data-generator \\
        --prompt-variant planning --tap-policy multi_no_final --tap-count 8 \\
        --pool none --max-think-tokens 256 --max-new-tokens 1024 \\
        --shard-index 0 --num-shards 4 --require-video-exists
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from think_gen.conditioning import (
    CACHE_SCHEMA_VERSION,
    QWEN3VL_IMAGE_TOKEN_ID,
    QWEN3VL_THINK_CLOSE_ID,
    QWEN3VL_VIDEO_TOKEN_ID,
    PromptVariant,
    TapConfig,
    TapPolicy,
    TokenRegion,
    build_messages,
    cache_path_for,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# VBVR metadata.parquet field names (mirrors think_gen.data).
VBVR_PROMPT = "prompt"
VBVR_VIDEO = "ground_truth_video_path"
VBVR_FIRST_FRAME = "first_frame_path"
VBVR_GENERATOR = "generator"

_DTYPES = {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"}


# --------------------------------------------------------------------------- #
# args
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    # data selection (mirrors prepare_vbvr.py). Source: parquet OR an existing
    # DiffSynth metadata.csv (video,prompt) — the latter gives feature caches for
    # EXACTLY the training clips, so conditioned SFT matches the no-VLM baseline.
    p.add_argument("--parquet", type=Path, default=None, help="VBVR metadata.parquet.")
    p.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="DiffSynth metadata.csv (video,prompt); alternative to --parquet.",
    )
    p.add_argument("--base-path", type=Path, required=True, help="Root *_path fields resolve to.")
    p.add_argument("--out", type=Path, required=True, help="Cache output root.")
    p.add_argument("--generators", type=str, default="", help="Comma-separated generators (all).")
    p.add_argument("--limit", type=int, default=0, help="Max total clips (0 = all).")
    p.add_argument("--per-generator-limit", type=int, default=0, help="Max clips per generator.")
    p.add_argument("--require-video-exists", action="store_true", help="Skip rows w/o video file.")
    p.add_argument(
        "--stratify",
        action="store_true",
        help="With --limit: sample evenly across generators (round-robin) so the "
        "set spans all task families/difficulties (for diagnostics).",
    )
    p.add_argument("--shard-index", type=int, default=0, help="This shard's index (0-based).")
    p.add_argument("--num-shards", type=int, default=1, help="Total shards (round-robin split).")
    p.add_argument("--overwrite", action="store_true", help="Re-extract even if cache exists.")
    # model / prompt / tap (see think_gen.conditioning)
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-VL-8B-Thinking", help="Frozen VLM.")
    p.add_argument(
        "--prompt-variant",
        type=str,
        default="planning",
        choices=[v.value for v in PromptVariant],
        help="Instruction wrapper.",
    )
    p.add_argument(
        "--tap-policy",
        type=str,
        default="multi_no_final",
        choices=[v.value for v in TapPolicy],
        help="Which layers to cache.",
    )
    p.add_argument("--tap-count", type=int, default=8, help="Layers for multi-layer policies.")
    p.add_argument(
        "--pool",
        type=str,
        default="none",
        choices=["none", "region_mean"],
        help="'none' keeps per-token states; 'region_mean' one vec/region/layer.",
    )
    p.add_argument(
        "--max-think-tokens",
        type=int,
        default=768,
        help="Cap cached reasoning tokens (keeps the tail; 0 = no cap). pool=none only. "
        "768 captures 100%% of observed 8B answers (max 705 tok).",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=list(_DTYPES),
        help="Storage + compute dtype.",
    )
    # two-stage cache (prefill stub + post-gen window) — see select_two_stage
    p.add_argument(
        "--two-stage",
        action="store_true",
        help="Cache TWO stages from one forward: prefill (img+instr+first-K think) "
        "and post-gen (img+instr+last-M think), via a stage_mask. pool=none only.",
    )
    p.add_argument(
        "--prefill-tokens",
        type=int,
        default=16,
        help="Two-stage: first-K think tokens kept for the prefill stage.",
    )
    p.add_argument(
        "--postgen-tokens",
        type=int,
        default=768,
        help="Two-stage: last-M think tokens kept for the post-gen stage.",
    )
    # generation
    p.add_argument("--max-new-tokens", type=int, default=1024, help="Max think-trace tokens.")
    p.add_argument("--temperature", type=float, default=0.6, help="Qwen3 Thinking recommends 0.6.")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=0, help="Sampling seed (per-run reproducibility).")
    p.add_argument("--device", type=str, default="cuda", help="Device for the VLM.")
    p.add_argument(
        "--save-think-text",
        action="store_true",
        help="Also store the decoded reasoning text in each cache (for inspection).",
    )
    return p.parse_args()


# --------------------------------------------------------------------------- #
# data selection
# --------------------------------------------------------------------------- #
def _stratified_sample(
    pool: list[dict[str, Any]],
    limit: int,
    seed: int,
    base_path: Path,
    require_exists: bool,
) -> list[dict[str, Any]]:
    """Round-robin one clip per generator per pass until ``limit`` is reached.

    Gives an even spread across task families (= VBVR difficulty proxy) rather
    than the dataset's natural proportions, so rare/hard families are guaranteed
    present. Existence is checked lazily here (only on candidates we actually
    pick) to avoid stat-ing the whole metadata set.
    """
    import random
    from collections import OrderedDict

    rng = random.Random(seed)
    groups: "OrderedDict[str, list]" = OrderedDict()
    for r in pool:
        groups.setdefault(str(r.get(VBVR_GENERATOR, "")), []).append(r)
    order = list(groups.keys())
    rng.shuffle(order)  # randomize family order so we don't bias toward early families
    for k in groups:
        rng.shuffle(groups[k])

    picked: list[dict[str, Any]] = []
    pos = {k: 0 for k in groups}
    while len(picked) < limit:
        progressed = False
        for k in order:
            while pos[k] < len(groups[k]):
                cand = groups[k][pos[k]]
                pos[k] += 1
                if require_exists and not (base_path / str(cand[VBVR_VIDEO])).is_file():
                    continue
                picked.append(cand)
                progressed = True
                break
            if len(picked) >= limit:
                break
        if not progressed:  # every family exhausted
            break
    return picked


def select_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load + filter rows for this shard (generators, limits, existence).

    Source is ``--metadata-csv`` (video,prompt; generator derived from the path's
    first dir) or ``--parquet`` (native VBVR fields).
    """
    import pandas as pd

    if args.metadata_csv is not None:
        frame = pd.read_csv(args.metadata_csv)
        samples = []
        for r in frame.to_dict(orient="records"):
            video = r.get("video")
            # VBVR clips store first_frame.png beside ground_truth.mp4 — read it
            # directly (fast) instead of decoding video frame 0.
            first_frame = str(Path(str(video)).parent / "first_frame.png") if video else None
            samples.append(
                {
                    VBVR_VIDEO: video,
                    VBVR_PROMPT: r.get("prompt"),
                    VBVR_FIRST_FRAME: first_frame,
                    VBVR_GENERATOR: str(video or "").split("/")[0],
                }
            )
        logger.info("Loaded %d rows from %s", len(samples), args.metadata_csv)
    else:
        frame = pd.read_parquet(args.parquet)
        samples = frame.to_dict(orient="records")
        logger.info("Loaded %d VBVR rows from %s", len(samples), args.parquet)

    if args.generators:
        wanted = {g.strip() for g in args.generators.split(",") if g.strip()}
        samples = [s for s in samples if str(s.get(VBVR_GENERATOR, "")) in wanted]
        logger.info("Filtered to %d generators -> %d rows", len(wanted), len(samples))

    if args.stratify and args.limit:
        # cheap pool (prompt/video present + per-gen-limit), then round-robin sample
        from collections import Counter

        pool: list[dict[str, Any]] = []
        per_gen = {}
        for sample in samples:
            if sample.get(VBVR_PROMPT) in (None, "") or sample.get(VBVR_VIDEO) in (None, ""):
                continue
            gen = str(sample.get(VBVR_GENERATOR, ""))
            if args.per_generator_limit and per_gen.get(gen, 0) >= args.per_generator_limit:
                continue
            pool.append(sample)
            per_gen[gen] = per_gen.get(gen, 0) + 1
        rows = _stratified_sample(
            pool, args.limit, args.seed, args.base_path, args.require_video_exists
        )
        mix = Counter(str(r.get(VBVR_GENERATOR, "")) for r in rows)
        logger.info(
            "stratified sample: %d clips across %d families: %s",
            len(rows),
            len(mix),
            dict(sorted(mix.items())),
        )
    else:
        rows = []
        per_gen = {}
        skipped_missing = 0
        for sample in samples:
            if sample.get(VBVR_PROMPT) in (None, "") or sample.get(VBVR_VIDEO) in (None, ""):
                continue
            gen = str(sample.get(VBVR_GENERATOR, ""))
            if args.per_generator_limit and per_gen.get(gen, 0) >= args.per_generator_limit:
                continue
            if (
                args.require_video_exists
                and not (args.base_path / str(sample[VBVR_VIDEO])).is_file()
            ):
                skipped_missing += 1
                continue
            rows.append(sample)
            per_gen[gen] = per_gen.get(gen, 0) + 1
            if args.limit and len(rows) >= args.limit:
                break
        logger.info(
            "Selected %d clips, %d generators (%d skipped: no video)",
            len(rows),
            len(per_gen),
            skipped_missing,
        )

    shard = rows[args.shard_index :: args.num_shards] if args.num_shards > 1 else rows
    logger.info(
        "shard %d/%d -> %d clips (of %d selected)",
        args.shard_index,
        args.num_shards,
        len(shard),
        len(rows),
    )
    return shard


def load_first_frame(row: dict[str, Any], base_path: Path) -> "Any":
    """Return the clip's first frame as a PIL image (first_frame_path, else video frame 0)."""
    from PIL import Image

    ff = row.get(VBVR_FIRST_FRAME)
    if ff:
        path = base_path / str(ff)
        if path.is_file():
            return Image.open(path).convert("RGB")
    # Fallback: decode frame 0 of the ground-truth video.
    import imageio

    reader = imageio.get_reader(str(base_path / str(row[VBVR_VIDEO])))
    try:
        frame0 = reader.get_data(0)
    finally:
        reader.close()
    return Image.fromarray(frame0).convert("RGB")


def load_input_frames(
    row: dict[str, Any], base_path: Path, num_frames: int = 1, max_side: int = 0
) -> list["Any"]:
    """Return the VLM's input frame(s) as a list of PIL images.

    ``num_frames == 1`` (the default) returns ``[load_first_frame(...)]`` UNCHANGED —
    identical single-frame behaviour to every existing cache (no resize). This is the
    only branch the deployable PLANNING/ENDSTATE/VLWM variants ever take.

    ``num_frames > 1`` is the OBSERVED_MOTION *ceiling* diagnostic: it uniformly
    samples ``num_frames`` RGB frames spanning the GT video (ThinkJEPA setup) — so it
    SEES THE FUTURE and is NOT deployable at generation time. When ``max_side > 0``
    each sampled frame is downscaled so its longest side ≤ ``max_side`` (keeps the
    multi-frame token count — and re-encode memory — bounded); the single-frame path
    is never resized.
    """
    from PIL import Image

    if num_frames <= 1:
        return [load_first_frame(row, base_path)]

    import imageio.v2 as imageio
    import numpy as np

    video_path = base_path / str(row[VBVR_VIDEO])
    # Prefer random access via the reported frame count; fall back to streaming a
    # fresh reader from frame 0 if the count is over-reported (common with ffmpeg).
    reader = imageio.get_reader(str(video_path), "ffmpeg")
    frames: list["Any"] = []
    try:
        meta = reader.get_meta_data()
        n = meta.get("nframes", None)
        if isinstance(n, int) and 0 < n < 10**7:
            idxs = np.linspace(0, n - 1, num=num_frames).round().astype(int)
            try:
                frames = [Image.fromarray(reader.get_data(int(i))).convert("RGB") for i in idxs]
            except (IndexError, RuntimeError):
                frames = []
    finally:
        reader.close()
    if len(frames) != num_frames:
        reader2 = imageio.get_reader(str(video_path), "ffmpeg")
        try:
            allf = [Image.fromarray(fr).convert("RGB") for fr in reader2]
        finally:
            reader2.close()
        if not allf:
            raise RuntimeError(f"no frames decoded from {video_path}")
        idxs = np.linspace(0, len(allf) - 1, num=num_frames).round().astype(int)
        frames = [allf[int(i)] for i in idxs]

    if max_side and max_side > 0:
        out = []
        for im in frames:
            w, h = im.size
            s = max(w, h)
            if s > max_side:
                scale = max_side / float(s)
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
            out.append(im)
        frames = out
    return frames


# --------------------------------------------------------------------------- #
# token-region tagging + pooling
# --------------------------------------------------------------------------- #
def compute_token_regions(
    full_ids: "Any", prompt_len: int, *, image_id: int, video_id: int, special_ids: "Any"
) -> "Any":
    """Tag each position with a :class:`TokenRegion` code (int8 tensor [seq]).

    Prompt tokens default to INSTRUCTION; chat-template specials → OTHER; image/
    video placeholders → IMAGE; everything generated (index ≥ prompt_len) → THINK.
    """
    import torch

    ids = full_ids
    regions = torch.full_like(ids, int(TokenRegion.INSTRUCTION), dtype=torch.int8)
    regions[torch.isin(ids, special_ids)] = int(TokenRegion.OTHER)
    regions[(ids == image_id) | (ids == video_id)] = int(TokenRegion.IMAGE)
    regions[prompt_len:] = int(TokenRegion.THINK)  # generated reasoning + answer tail
    return regions


def pool_features(
    hidden: "Any", regions: "Any", pool: str, max_think_tokens: int
) -> tuple["Any", "Any"]:
    """Apply the storage policy to ``hidden`` ``[L, seq, d]`` + ``regions`` ``[seq]``.

    ``none``: drop OTHER (scaffolding), cap THINK to its last ``max_think_tokens``.
    ``region_mean``: one mean vector per {IMAGE, INSTRUCTION, THINK} per layer →
    ``[L, 3, d]`` (rows ordered IMAGE, INSTRUCTION, THINK; empty region → zeros).
    """
    import torch

    if pool == "region_mean":
        order = [TokenRegion.IMAGE, TokenRegion.INSTRUCTION, TokenRegion.THINK]
        means, tags = [], []
        for reg in order:
            mask = regions == int(reg)
            if mask.any():
                means.append(hidden[:, mask, :].mean(dim=1))  # [L, d]
            else:
                means.append(torch.zeros(hidden.shape[0], hidden.shape[2], dtype=hidden.dtype))
            tags.append(int(reg))
        return torch.stack(means, dim=1), torch.tensor(tags, dtype=torch.int8)

    # pool == "none": keep IMAGE + INSTRUCTION + (tail-capped) THINK; drop OTHER.
    keep = regions != int(TokenRegion.OTHER)
    if max_think_tokens > 0:
        think_pos = (regions == int(TokenRegion.THINK)).nonzero(as_tuple=True)[0]
        if think_pos.numel() > max_think_tokens:
            drop = think_pos[:-max_think_tokens]  # keep the LAST K (incl. final answer)
            keep[drop] = False
    return hidden[:, keep, :].contiguous(), regions[keep].contiguous()


def select_two_stage(
    hidden: "Any", regions: "Any", prefill_tokens: int, postgen_tokens: int
) -> tuple["Any", "Any", "Any"]:
    """Two-stage selection from ONE causal forward → (hidden, regions, stage_mask).

    A decoder is causal, so the hidden state at position *i* is identical whether or
    not later tokens were generated. So both conditioning stages come from the SAME
    re-encoded sequence — we just keep two column sets and tag each kept column with
    a stage bitmask (image+instruction is shared by both, stored once):

      * **prefill stage** = IMAGE + INSTRUCTION + the FIRST ``prefill_tokens`` of the
        generated THINK trace (ThinkJEPA-style encoder + short ~16-token AR stub).
      * **post-gen stage** = IMAGE + INSTRUCTION + the LAST ``postgen_tokens`` of the
        generated THINK trace (the committed plan / conclusion; ThinkLess: the states
        near ``</think>`` are the information-rich ones).

    Kept generated columns = the union of the first-K and last-M think positions
    (these overlap when the trace is short, leaving a gap in the middle only when it
    is long), so the image (the storage-dominant region) is never duplicated.

    Args:
        hidden: ``[L, seq, d]`` tapped hidden states.
        regions: ``[seq]`` int8 region tags (OTHER/IMAGE/INSTRUCTION/THINK).
        prefill_tokens: first-K think tokens for the prefill stage (e.g. 16).
        postgen_tokens: last-M think tokens for the post-gen stage (e.g. 768).

    Returns:
        ``(hidden_keep [L, T, d], regions_keep [T] int8, stage_mask [T] int8)`` where
        ``stage_mask`` is a bitmask: bit0 (=1) → in the prefill view, bit1 (=2) → in
        the post-gen view (context columns carry 3 = both).
    """
    import torch

    seq = regions.shape[0]
    is_ctx = (regions == int(TokenRegion.IMAGE)) | (regions == int(TokenRegion.INSTRUCTION))
    think_pos = (regions == int(TokenRegion.THINK)).nonzero(as_tuple=True)[0]
    g = int(think_pos.numel())
    prefill_sel = think_pos[: max(0, prefill_tokens)] if prefill_tokens > 0 else think_pos[:0]
    postgen_sel = (
        think_pos[-postgen_tokens:] if (postgen_tokens > 0 and g > postgen_tokens) else think_pos
    )

    keep = is_ctx.clone()
    keep[prefill_sel] = True
    keep[postgen_sel] = True

    stage = torch.zeros(seq, dtype=torch.int8)
    stage[is_ctx] = 3  # image + instruction: shared by both stages
    stage[prefill_sel] = stage[prefill_sel] | 1  # bit0 = prefill view
    stage[postgen_sel] = stage[postgen_sel] | 2  # bit1 = post-gen view

    return (hidden[:, keep, :].contiguous(), regions[keep].contiguous(), stage[keep].contiguous())


# --------------------------------------------------------------------------- #
# per-clip extraction
# --------------------------------------------------------------------------- #
@dataclass
class _Models:
    """Loaded VLM + processor + resolved ids/dtype, built once per process."""

    model: Any
    processor: Any
    tap_layers: list[int]
    image_id: int
    video_id: int
    think_close_id: int
    special_ids: Any
    torch_dtype: Any


def load_models(args: argparse.Namespace, cfg: TapConfig) -> _Models:
    """Load the frozen VLM + processor and resolve tap layers / token ids."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dtype = getattr(torch, _DTYPES[args.dtype])
    logger.info("Loading %s (dtype=%s) on %s ...", args.model_id, args.dtype, args.device)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(args.model_id, dtype=dtype)
        .to(args.device)
        .eval()
    )
    processor = AutoProcessor.from_pretrained(args.model_id)

    num_layers = int(model.config.text_config.num_hidden_layers)
    cfg.resolve(num_layers)
    logger.info("Model depth=%d -> tap=%s (%s)", num_layers, cfg.tap_layers, cfg.policy.value)

    # Prefer ids from the loaded config/tokenizer; fall back to documented literals.
    tok = processor.tokenizer
    image_id = int(getattr(model.config, "image_token_id", QWEN3VL_IMAGE_TOKEN_ID))
    video_id = int(getattr(model.config, "video_token_id", QWEN3VL_VIDEO_TOKEN_ID))
    close = tok.convert_tokens_to_ids("</think>")
    think_close_id = int(close) if isinstance(close, int) and close >= 0 else QWEN3VL_THINK_CLOSE_ID
    special_ids = torch.tensor(sorted(set(tok.all_special_ids)), dtype=torch.long)
    return _Models(
        model, processor, cfg.tap_layers, image_id, video_id, think_close_id, special_ids, dtype
    )


def extract_one(
    m: _Models, image: "Any", prompt_text: str, variant: PromptVariant, args: argparse.Namespace
) -> dict[str, Any]:
    """Generate the think trace, re-encode, tap layers, tag regions → cache dict."""
    import torch

    messages = build_messages(prompt_text, image, variant)
    inputs = m.processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(m.model.device)
    inputs.pop("token_type_ids", None)  # Qwen3VL processor may emit this; generate rejects it
    prompt_len = int(inputs["input_ids"].shape[1])

    # 1) generate the reasoning trace (sampling; Thinking models must not be greedy)
    gen = m.model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    full_ids = gen[0]  # [seq] = prompt + generated
    gen_len = int(full_ids.shape[0] - prompt_len)

    # 2) re-encode the full sequence in one clean forward (re-pass vision inputs)
    mask = torch.ones((1, full_ids.shape[0]), dtype=torch.long, device=full_ids.device)
    re_inputs: dict[str, Any] = {"input_ids": full_ids.unsqueeze(0), "attention_mask": mask}
    for k in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        if k in inputs:
            re_inputs[k] = inputs[k]
    # Qwen3-VL M-RoPE needs mm_token_type_ids (text=0/image=1/video=2) for the
    # FULL [prompt+generated] sequence. The processor only returns it for the
    # prompt, so rebuild from ids (generated tokens are all text); generate()
    # handled this internally but our explicit forward must supply it.
    if "image_grid_thw" in re_inputs or "video_grid_thw" in re_inputs:
        mm_tt = torch.zeros_like(full_ids)
        mm_tt[full_ids == m.image_id] = 1
        mm_tt[full_ids == m.video_id] = 2
        re_inputs["mm_token_type_ids"] = mm_tt.unsqueeze(0)
    out = m.model(**re_inputs, output_hidden_states=True, return_dict=True, use_cache=False)

    # 3) tap layers → [L, seq, d]; tag regions; pool/cap
    hs = out.hidden_states  # tuple len num_layers+1, each [1, seq, d]
    hidden = torch.stack([hs[i][0] for i in m.tap_layers], dim=0).to(m.torch_dtype).cpu()
    regions = compute_token_regions(
        full_ids.cpu(),
        prompt_len,
        image_id=m.image_id,
        video_id=m.video_id,
        special_ids=m.special_ids,
    )
    stage_mask = None
    if getattr(args, "two_stage", False):
        hidden, regions, stage_mask = select_two_stage(
            hidden, regions, args.prefill_tokens, args.postgen_tokens
        )
    else:
        hidden, regions = pool_features(hidden, regions, args.pool, args.max_think_tokens)

    # Locate the answer region: tokens AFTER the last </think> are the committed
    # plan; if </think> never appears the model was truncated mid-reasoning (no
    # answer). num_answer_tokens drives the "is the window big enough" analysis.
    ids = full_ids.tolist()
    try:  # split on the LAST </think> (Qwen3 convention) -> position after the tag
        cut = len(ids) - ids[::-1].index(m.think_close_id)
        answer_closed = True
    except ValueError:  # no </think> emitted -> truncated; all generated is reasoning
        cut = len(ids)
        answer_closed = False
    num_answer_tokens = len(ids) - cut

    record: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "hidden": hidden,  # [L, T, d]
        "tap_layers": list(m.tap_layers),
        "token_region": regions,  # [T] int8
        "num_image_tokens": int((regions == int(TokenRegion.IMAGE)).sum()),
        "num_think_tokens_generated": gen_len,
        "num_answer_tokens": num_answer_tokens,  # tokens after </think> (the plan)
        "answer_closed": answer_closed,  # False => hit max_new_tokens still reasoning
        "prompt": prompt_text,
    }
    if stage_mask is not None:
        record["stage_mask"] = stage_mask  # [T] int8; bit0=prefill view, bit1=postgen view
        record["two_stage"] = True
        record["prefill_tokens"] = args.prefill_tokens
        record["postgen_tokens"] = args.postgen_tokens
    if args.save_think_text:
        record["think_text"] = m.processor.tokenizer.decode(
            ids[prompt_len:cut], skip_special_tokens=True
        )
        record["answer_text"] = m.processor.tokenizer.decode(ids[cut:], skip_special_tokens=True)
    return record


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Extract + cache VLM features for the selected VBVR shard."""
    args = parse_args()
    if (args.parquet is None) == (args.metadata_csv is None):
        raise SystemExit("pass exactly one of --parquet or --metadata-csv")
    # Multi-frame (OBSERVED_MOTION ceiling) is wired ONLY through the vLLM extractor
    # (extract_vlm_features_vllm.py, which exposes --num-input-frames + passes a frame
    # LIST to build_messages). This HF path always loads a single frame below, so under
    # a multi-frame prompt it would silently feed ONE frame -> a wrong, non-comparable
    # cache. Fail loudly instead of producing that footgun.
    if PromptVariant(args.prompt_variant) is PromptVariant.OBSERVED_MOTION:
        raise SystemExit(
            "prompt-variant 'observed_motion' is a MULTI-FRAME ceiling diagnostic and is "
            "supported ONLY by the vLLM extractor (scripts/data/extract_vlm_features_vllm.py, "
            "--num-input-frames > 1). This single-frame HF extractor would feed one frame under "
            "a multi-frame prompt."
        )
    cfg = TapConfig(
        model_id=args.model_id,
        prompt_variant=PromptVariant(args.prompt_variant),
        policy=TapPolicy(args.tap_policy),
        layer_count=args.tap_count,
        max_think_tokens=args.max_think_tokens,
        pool=args.pool,
        dtype=args.dtype,
    )
    rows = select_rows(args)
    if not rows:
        logger.warning("No clips selected; nothing to do.")
        return

    import torch

    torch.manual_seed(args.seed)
    m = load_models(args, cfg)

    # Self-describing manifest (all shards write the same content; harmless).
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "extract_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    done = skipped = failed = 0
    t0 = time.time()
    for i, row in enumerate(rows):
        video_rel = str(row[VBVR_VIDEO])
        out_path = cache_path_for(args.out, video_rel)
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            image = load_first_frame(row, args.base_path)
            with torch.inference_mode():
                record = extract_one(m, image, str(row[VBVR_PROMPT]), cfg.prompt_variant, args)
            record["config"] = cfg.to_dict()
            record["video"] = video_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".pt.tmp")  # atomic: write tmp then rename
            torch.save(record, tmp)
            tmp.rename(out_path)
            done += 1
        except Exception as exc:  # keep a long batch alive on one bad clip
            failed += 1
            logger.exception("FAILED %s: %s", video_rel, exc)
        if (i + 1) % 25 == 0:
            rate = done / max(1e-9, time.time() - t0)
            logger.info(
                "[%d/%d] done=%d skip=%d fail=%d (%.2f clips/s)",
                i + 1,
                len(rows),
                done,
                skipped,
                failed,
                rate,
            )

    logger.info(
        "DONE shard %d/%d: extracted=%d skipped=%d failed=%d -> %s",
        args.shard_index,
        args.num_shards,
        done,
        skipped,
        failed,
        args.out,
    )


if __name__ == "__main__":
    main()
