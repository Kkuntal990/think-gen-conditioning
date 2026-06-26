"""vLLM-accelerated VLM feature extraction (drop-in faster path for the HF one).

``extract_vlm_features.py`` does ``model.generate`` (autoregressive, ~1024 tokens
per clip — the bottleneck: ~101 s/clip when 5 procs share an A100) then a separate
``output_hidden_states`` forward to tap the cached layers. This script keeps that
re-encode **identical** (so the ``.pt`` caches are byte-compatible) but replaces
*only* generation with **vLLM continuous batching**, which saturates the GPU
instead of running batch-1×5. One vLLM proc/GPU (no 5-proc model-load herd).

Pipeline per batch of clips:
    HF processor builds the prompt (same messages, same chat template) →
    vLLM.generate(text prompt + PIL image) → generated token ids →
    full_ids = HF prompt_ids + gen ids → HF forward(output_hidden_states) → tap →
    region-tag → pool → cache  (exactly steps 2-3 of extract_vlm_features.extract_one)

Parity:
  * vLLM processes the image its OWN way (single image -> grid_t=2 -> ~2x the image
    tokens HF makes; temporal, NOT spatial -> same pixels, duplicated in time). So
    we do NOT feed vLLM the HF token ids. vLLM gets a text prompt + the PIL image
    and only its GENERATED token ids are kept; those are appended to HF's prompt ids
    for the re-encode, so the cached hidden states use HF's exact image view
    (identical to the existing HF caches + the eval harness).
  * Sampling MATCHES the HF extractor (temp 0.6 / top_p 0.95 / top_k 20 / 1024)
    so vLLM caches are consistent with the already-extracted clips AND the eval
    harness. (NOT the model card's temp 1.0 / 40960 — that would be a different
    experiment; revisit deliberately.)
  * Hidden states still come from the HF forward — vLLM's generate() path exposes
    none (confirmed), and a causal prefill reproduces the per-token states.

Memory (80 GB A100): vLLM at ``--vllm-gpu-mem 0.7`` (~56 GB) + the HF re-encode
model (~8 GB) + a one-clip prefill fits with headroom. Load order is vLLM first
(it profiles free memory at startup), then the HF model.

Resumable (skips existing caches) + shardable (``--shard-index/--num-shards``);
run as 8 pods × 1 proc = 8 shards.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # so `import extract_vlm_features` (same dir) resolves

from think_gen.conditioning import (  # noqa: E402
    CACHE_SCHEMA_VERSION,
    PromptVariant,
    TapConfig,
    TapPolicy,
    TokenRegion,
    build_messages,
    cache_path_for,
)

# Reuse the HF extractor's helpers verbatim → identical cache bytes.
from extract_vlm_features import (  # noqa: E402
    VBVR_PROMPT,
    VBVR_VIDEO,
    _DTYPES,
    compute_token_regions,
    load_first_frame,
    load_models,
    pool_features,
    select_rows,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse args: the HF extractor's args + the vLLM batching knobs."""
    p = argparse.ArgumentParser(description=__doc__)
    # data selection (mirror extract_vlm_features.py)
    p.add_argument("--parquet", default=None)
    p.add_argument("--metadata-csv", default=None)
    p.add_argument("--base-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--generators", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--per-generator-limit", type=int, default=0)
    p.add_argument("--require-video-exists", action="store_true")
    p.add_argument("--stratify", action="store_true",
                   help="With --limit: even round-robin across generators (mixed family/difficulty).")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    # model / prompt / tap (MUST match the HF extractor for cache parity)
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-4B-Thinking")
    p.add_argument("--prompt-variant", default="planning",
                   choices=[v.value for v in PromptVariant])
    p.add_argument("--tap-policy", default="multi_no_final",
                   choices=[v.value for v in TapPolicy])
    p.add_argument("--tap-count", type=int, default=8)
    p.add_argument("--pool", default="none", choices=["none", "region_mean"])
    p.add_argument("--max-think-tokens", type=int, default=768)
    p.add_argument("--dtype", default="bfloat16", choices=list(_DTYPES))
    # generation (matched to the HF extractor defaults)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-think-text", action="store_true")
    # vLLM knobs
    p.add_argument("--batch-size", type=int, default=64,
                   help="Clips per vLLM.generate call (also the re-encode chunk).")
    p.add_argument("--vllm-gpu-mem", type=float, default=0.7,
                   help="vLLM gpu_memory_utilization; leaves room for the HF model.")
    p.add_argument("--vllm-max-model-len", type=int, default=3072,
                   help="prompt(~1237) + max_new_tokens(1024) headroom.")
    p.add_argument("--vllm-max-num-seqs", type=int, default=64,
                   help="vLLM concurrent sequences (continuous batching width).")
    return p.parse_args()


def build_prompt_inputs(m: Any, image: Any, prompt_text: str, variant: PromptVariant):
    """HF processor → (prompt_str for vLLM, HF prompt_token_ids, prompt_len, vis).

    The text prompt drives vLLM generation (vLLM re-processes the image itself).
    The tokenized HF ids + vision tensors drive the re-encode, so the cached hidden
    states use HF's exact image view — identical to ``extract_one``.
    """
    messages = build_messages(prompt_text, image, variant)
    prompt_str = m.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = m.processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    prompt_ids = inputs["input_ids"][0].tolist()
    # keep only the vision tensors needed for the re-encode forward
    vis = {k: inputs[k] for k in
           ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
           if k in inputs}
    return prompt_str, prompt_ids, len(prompt_ids), vis


def reencode_to_record(m: Any, full_ids: Any, prompt_len: int, gen_len: int,
                       vis: dict, args: argparse.Namespace, prompt_text: str) -> dict:
    """Steps 2-3 of extract_one, verbatim: re-encode → tap → region → pool → record."""
    import torch

    mask = torch.ones((1, full_ids.shape[0]), dtype=torch.long, device=full_ids.device)
    re_inputs: dict[str, Any] = {"input_ids": full_ids.unsqueeze(0), "attention_mask": mask}
    for k, v in vis.items():
        re_inputs[k] = v.to(m.model.device)
    # Qwen3-VL M-RoPE needs mm_token_type_ids over the FULL sequence (generated
    # tokens are all text); rebuild from ids (matches extract_vlm_features).
    if "image_grid_thw" in re_inputs or "video_grid_thw" in re_inputs:
        mm_tt = torch.zeros_like(full_ids)
        mm_tt[full_ids == m.image_id] = 1
        mm_tt[full_ids == m.video_id] = 2
        re_inputs["mm_token_type_ids"] = mm_tt.unsqueeze(0)
    out = m.model(**re_inputs, output_hidden_states=True, return_dict=True, use_cache=False)

    hs = out.hidden_states  # tuple len num_layers+1, each [1, seq, d]
    hidden = torch.stack([hs[i][0] for i in m.tap_layers], dim=0).to(m.torch_dtype).cpu()
    regions = compute_token_regions(
        full_ids.cpu(), prompt_len, image_id=m.image_id, video_id=m.video_id,
        special_ids=m.special_ids,
    )
    hidden, regions = pool_features(hidden, regions, args.pool, args.max_think_tokens)

    # Answer region = tokens after the last </think> (the committed plan); absent
    # => truncated mid-reasoning. Mirrors extract_vlm_features.extract_one.
    ids = full_ids.tolist()
    try:
        cut = len(ids) - ids[::-1].index(m.think_close_id)
        answer_closed = True
    except ValueError:
        cut = len(ids)
        answer_closed = False
    num_answer_tokens = len(ids) - cut

    record: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "hidden": hidden,
        "tap_layers": list(m.tap_layers),
        "token_region": regions,
        "num_image_tokens": int((regions == int(TokenRegion.IMAGE)).sum()),
        "num_think_tokens_generated": gen_len,
        "num_answer_tokens": num_answer_tokens,  # tokens after </think> (the plan)
        "answer_closed": answer_closed,  # False => hit max_new_tokens still reasoning
        "prompt": prompt_text,
    }
    if args.save_think_text:
        tok = m.processor.tokenizer
        record["think_text"] = tok.decode(ids[prompt_len:cut], skip_special_tokens=True)
        record["answer_text"] = tok.decode(ids[cut:], skip_special_tokens=True)
    return record


def main() -> None:
    """Extract + cache VLM features for the selected VBVR shard, via vLLM generation."""
    from pathlib import Path

    import torch
    from vllm import LLM, SamplingParams

    args = parse_args()
    args.parquet = Path(args.parquet) if args.parquet else None
    args.metadata_csv = Path(args.metadata_csv) if args.metadata_csv else None
    args.base_path = Path(args.base_path)
    args.out = Path(args.out)
    if (args.parquet is None) == (args.metadata_csv is None):
        raise SystemExit("pass exactly one of --parquet or --metadata-csv")

    cfg = TapConfig(
        model_id=args.model_id, prompt_variant=PromptVariant(args.prompt_variant),
        policy=TapPolicy(args.tap_policy), layer_count=args.tap_count,
        max_think_tokens=args.max_think_tokens, pool=args.pool, dtype=args.dtype,
    )
    rows = select_rows(args)
    if not rows:
        logger.warning("No clips selected; nothing to do.")
        return

    # vLLM FIRST (it profiles free GPU memory at startup), then the HF model.
    logger.info("Loading vLLM %s (gpu_mem=%.2f, max_len=%d) ...",
                args.model_id, args.vllm_gpu_mem, args.vllm_max_model_len)
    llm = LLM(
        model=args.model_id,
        gpu_memory_utilization=args.vllm_gpu_mem,
        max_model_len=args.vllm_max_model_len,
        max_num_seqs=args.vllm_max_num_seqs,
        limit_mm_per_prompt={"image": 1},
        dtype=args.dtype,
        enforce_eager=False,
        trust_remote_code=True,
    )
    sampling = SamplingParams(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        max_tokens=args.max_new_tokens, seed=args.seed,
    )
    m = load_models(args, cfg)  # HF re-encode model + processor + resolved tap layers

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "extract_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    # rows still needing a cache (resume-safe)
    todo = [r for r in rows
            if args.overwrite or not cache_path_for(args.out, str(r[VBVR_VIDEO])).exists()]
    logger.info("shard %d/%d: %d clips, %d need extraction (batch=%d)",
                args.shard_index, args.num_shards, len(rows), len(todo), args.batch_size)

    done = failed = 0
    logged = False
    t0 = time.time()
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start : start + args.batch_size]
        prepared = []  # (row, prompt_ids, prompt_len, vis, request)
        for row in batch:
            try:
                image = load_first_frame(row, args.base_path)
                pstr, pid, plen, vis = build_prompt_inputs(
                    m, image, str(row[VBVR_PROMPT]), cfg.prompt_variant)
                req = {"prompt": pstr, "multi_modal_data": {"image": image}}
                prepared.append((row, pid, plen, vis, req))
            except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the shard
                failed += 1
                logger.warning("prep FAILED %s (%s)", row.get(VBVR_VIDEO), exc)
        if not prepared:
            continue

        outputs = llm.generate([p[4] for p in prepared], sampling, use_tqdm=False)

        for (row, pid, plen, vis, _), out in zip(prepared, outputs):
            video_rel = str(row[VBVR_VIDEO])
            try:
                gen_ids = list(out.outputs[0].token_ids)
                if not logged:
                    logger.info(
                        "token counts: HF prompt=%d (cache image view), vLLM prompt=%d "
                        "(its own image proc), gen=%d", plen, len(out.prompt_token_ids or []),
                        len(gen_ids))
                    logged = True
                full_ids = torch.tensor(pid + gen_ids, dtype=torch.long, device=m.model.device)
                with torch.inference_mode():
                    record = reencode_to_record(
                        m, full_ids, plen, len(gen_ids), vis, args, str(row[VBVR_PROMPT]))
                record["config"] = cfg.to_dict()
                record["video"] = video_rel
                out_path = cache_path_for(args.out, video_rel)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_suffix(".pt.tmp")
                torch.save(record, tmp)
                tmp.rename(out_path)
                done += 1
            except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the shard
                failed += 1
                logger.warning("extract FAILED %s (%s)", video_rel, exc)

        rate = done / max(1e-9, time.time() - t0)
        logger.info("[%d/%d] done=%d fail=%d (%.3f clips/s, %.0f/hr)",
                    min(start + args.batch_size, len(todo)), len(todo),
                    done, failed, rate, rate * 3600)

    logger.info("DONE shard %d/%d: extracted=%d failed=%d -> %s",
                args.shard_index, args.num_shards, done, failed, args.out)


if __name__ == "__main__":
    main()
