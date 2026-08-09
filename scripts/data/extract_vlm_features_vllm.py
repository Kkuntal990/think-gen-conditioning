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

# Reuse the HF extractor's helpers verbatim → identical cache bytes.
from extract_vlm_features import (  # noqa: E402
    _DTYPES,
    VBVR_PROMPT,
    VBVR_VIDEO,
    _Models,
    compute_token_regions,
    load_input_frames,
    load_models,
    pool_features,
    select_rows,
    select_two_stage,
)

from think_gen.conditioning import (  # noqa: E402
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

# Qwen's official "thinking budget" bridge: forced (before </think>) when the token
# budget is hit, so the model transitions into a coherent answer instead of a bare cut.
_QWEN_BRIDGE = "I have to give the solution based on the thinking directly now.</think>"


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
    p.add_argument(
        "--stratify",
        action="store_true",
        help="With --limit: even round-robin across generators (mixed family/difficulty).",
    )
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    # PHASE SPLIT (required for models too big to co-host vLLM + the HF re-encode).
    # `both` (default) keeps the single-pass 8B behaviour byte-identical. For the 32B
    # (66 GB of weights) the two cannot share an 80 GB card, so run `generate` (vLLM
    # owns the whole GPU -> a large KV cache -> big batches) then `encode` (HF owns it).
    # Only the GENERATED token ids cross the boundary; the prompt ids and vision tensors
    # are recomputed in `encode` from the same frame, which is deterministic.
    p.add_argument("--phase", default="both", choices=("both", "generate", "encode"))
    p.add_argument(
        "--gen-jsonl",
        default=None,
        help="Phase boundary file. `generate` writes it, `encode` reads it. "
        "Required unless --phase both.",
    )
    # model / prompt / tap (MUST match the HF extractor for cache parity)
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Thinking")
    p.add_argument("--prompt-variant", default="planning", choices=[v.value for v in PromptVariant])
    p.add_argument("--tap-policy", default="multi_no_final", choices=[v.value for v in TapPolicy])
    p.add_argument("--tap-count", type=int, default=8)
    p.add_argument("--pool", default="none", choices=["none", "region_mean"])
    p.add_argument("--max-think-tokens", type=int, default=768)
    # two-stage cache (prefill stub + post-gen window) — see select_two_stage
    p.add_argument(
        "--two-stage",
        action="store_true",
        help="Cache TWO stages from one forward (prefill img+instr+first-K think; "
        "post-gen img+instr+last-M think) via a stage_mask.",
    )
    p.add_argument("--prefill-tokens", type=int, default=16)
    p.add_argument("--postgen-tokens", type=int, default=768)
    p.add_argument("--dtype", default="bfloat16", choices=list(_DTYPES))
    # multi-frame OBSERVED_MOTION ceiling (uses the FUTURE video -> NOT deployable).
    # Default 1 keeps EVERY existing single-frame cache byte-identical.
    p.add_argument(
        "--num-input-frames",
        type=int,
        default=1,
        help="Frames fed to the VLM. 1 (default) = the first frame only (deployable). "
        ">1 uniformly samples N frames spanning the GT video (ThinkJEPA CEILING; "
        "sees the future). Use with --prompt-variant observed_motion.",
    )
    p.add_argument(
        "--frame-max-side",
        type=int,
        default=384,
        help="For --num-input-frames>1: downscale each frame so its longest side <= "
        "this (bounds token count / re-encode memory). Ignored for single-frame.",
    )
    # generation (matched to the HF extractor defaults)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-think-text", action="store_true")
    # vLLM knobs
    p.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Clips per vLLM.generate call (also the re-encode chunk).",
    )
    p.add_argument(
        "--vllm-gpu-mem",
        type=float,
        default=0.7,
        help="vLLM gpu_memory_utilization; leaves room for the HF model.",
    )
    p.add_argument(
        "--vllm-kv-cache-dtype",
        default="auto",
        choices=("auto", "fp8", "fp8_e5m2", "fp8_e4m3"),
        help="KV cache dtype. fp8 doubles concurrency at TP=1; it cannot affect the "
        "cached hidden states, which come from the separate bf16 HF encode pass.",
    )
    p.add_argument(
        "--tensor-parallel",
        type=int,
        default=1,
        help="vLLM tensor_parallel_size. >1 is what makes a 32B usable: the weights "
        "split across cards, so the freed memory becomes KV cache (TP=2 on 2x80GB "
        "gives ~80GB of KV vs ~8GB at TP=1 -> ~10x the concurrent sequences).",
    )
    p.add_argument(
        "--vllm-max-model-len",
        type=int,
        default=3072,
        help="prompt(~1237) + max_new_tokens(1024) headroom.",
    )
    p.add_argument(
        "--vllm-max-num-seqs",
        type=int,
        default=64,
        help="vLLM concurrent sequences (continuous batching width).",
    )
    # reasoning length control (vLLM thinking_token_budget; 0 = off / unbounded)
    p.add_argument(
        "--thinking-budget",
        type=int,
        default=0,
        help=">0 forces </think> after N tokens inside <think> via vLLM's "
        "ReasoningBudgetLogitsProcessor (needs --reasoning-parser). 0=off.",
    )
    p.add_argument(
        "--reasoning-parser",
        default="qwen3",
        help="vLLM reasoning parser; required for --thinking-budget to fire.",
    )
    p.add_argument(
        "--reasoning-end-str",
        default=_QWEN_BRIDGE,
        help="String forced when the budget is hit. Qwen's official bridge phrase "
        "(before </think>) keeps the forced answer coherent vs a bare cut.",
    )
    return p.parse_args()


def build_llm_and_sampling(args: argparse.Namespace):
    """Construct the vLLM ``LLM`` + ``SamplingParams``, wiring the thinking budget.

    The budget path (``--thinking-budget > 0``) needs BOTH a reasoning parser on the
    ``LLM`` and ``thinking_token_budget`` on ``SamplingParams``. vLLM's offline
    plumbing for this has shifted across releases and been buggy on some builds
    (the whole point of the smoke), so we try the documented 0.23 shape first and
    fall back, logging exactly which path took. If the budget is requested but no
    wiring works, we RAISE — a silent no-op (caches that look bounded but aren't)
    is the dangerous failure we must avoid.
    """
    from vllm import LLM, SamplingParams

    base_llm = dict(
        model=args.model_id,
        # Dense models past ~20B do not fit one 80 GB card in bf16 (33B = 66 GB of weights
        # before any KV cache), so the LLM must be shardable. Defaults to 1, so every existing
        # caller is unaffected.
        tensor_parallel_size=getattr(args, "tensor_parallel", 1),
        gpu_memory_utilization=args.vllm_gpu_mem,
        max_model_len=args.vllm_max_model_len,
        max_num_seqs=args.vllm_max_num_seqs,
        limit_mm_per_prompt={"image": max(1, args.num_input_frames)},
        dtype=args.dtype,
        enforce_eager=False,
        trust_remote_code=True,
    )
    # fp8 KV halves cache memory -> ~2x the concurrent sequences when the weights leave
    # little room (a 33B at TP=1). Safe for THIS pipeline specifically: generation only
    # produces token ids, and the cached hidden states come from a separate bf16 HF
    # forward in `--phase encode`, so KV precision never reaches the saved features.
    kv_dtype = getattr(args, "vllm_kv_cache_dtype", "auto")
    if kv_dtype and kv_dtype != "auto":
        base_llm["kv_cache_dtype"] = kv_dtype
    base_sampling = dict(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    if args.thinking_budget <= 0:
        logger.info(
            "Loading vLLM %s (gpu_mem=%.2f, max_len=%d) — NO thinking budget",
            args.model_id,
            args.vllm_gpu_mem,
            args.vllm_max_model_len,
        )
        return LLM(**base_llm), SamplingParams(**base_sampling), False

    logger.info(
        "Loading vLLM %s with thinking_budget=%d (parser=%s) ...",
        args.model_id,
        args.thinking_budget,
        args.reasoning_parser,
    )

    # --- wire the reasoning parser onto the LLM (3 known API shapes) ---
    llm = None
    last_err: Exception | None = None
    try:  # vLLM 0.23 documented: reasoning_parser + ReasoningConfig
        from vllm.config import ReasoningConfig

        llm = LLM(
            **base_llm,
            reasoning_parser=args.reasoning_parser,
            reasoning_config=ReasoningConfig(
                reasoning_start_str="<think>", reasoning_end_str=args.reasoning_end_str
            ),
        )
        logger.info("reasoning wiring: LLM(reasoning_parser=, reasoning_config=ReasoningConfig)")
    except Exception as e:  # noqa: BLE001
        last_err = e
        logger.warning("reasoning_config path failed (%s); trying reasoning_parser only", e)
        try:
            llm = LLM(**base_llm, reasoning_parser=args.reasoning_parser)
            logger.info("reasoning wiring: LLM(reasoning_parser=) only")
        except Exception as e2:  # noqa: BLE001
            last_err = e2
            logger.warning("reasoning_parser kwarg failed (%s); trying enable_reasoning", e2)
            try:  # older builds
                llm = LLM(**base_llm, enable_reasoning=True, reasoning_parser=args.reasoning_parser)
                logger.info("reasoning wiring: LLM(enable_reasoning=True, reasoning_parser=)")
            except Exception as e3:  # noqa: BLE001
                last_err = e3
    if llm is None:
        raise RuntimeError(
            f"--thinking-budget set but no LLM reasoning wiring worked (last: {last_err}). "
            "Inspect `python -c 'import vllm,inspect; print(inspect.signature(vllm.LLM))'` "
            "in this build and update build_llm_and_sampling."
        )

    # --- thinking_token_budget on SamplingParams ---
    try:
        sampling = SamplingParams(**base_sampling, thinking_token_budget=args.thinking_budget)
        logger.info("SamplingParams(thinking_token_budget=%d) accepted", args.thinking_budget)
    except TypeError as e:
        raise RuntimeError(
            f"SamplingParams rejected thinking_token_budget in this vLLM build ({e}). "
            "Budget would be a silent no-op — aborting. Check the 0.23 API / PR #43402."
        )
    return llm, sampling, True


def load_processor_only(args: argparse.Namespace, cfg: TapConfig) -> _Models:
    """Load the processor + config WITHOUT model weights (for ``--phase generate``).

    The generate phase only needs the chat template, the tokenizer and the resolved tap
    layers; pulling 66 GB of 32B weights onto the card would leave vLLM no room. Depth
    and the special token ids come from the config/tokenizer, so the resulting ids are
    identical to what ``load_models`` would produce.

    Args:
        args: Parsed CLI args (uses ``model_id`` and ``dtype``).
        cfg: Tap config; ``resolve`` is called on it with the model depth.

    Returns:
        A ``_Models`` whose ``model`` is ``None``. Anything touching ``.model`` must not
        run in this phase.
    """
    import torch
    from transformers import AutoConfig, AutoProcessor

    dtype = getattr(torch, _DTYPES[args.dtype])
    logger.info("Loading processor + config ONLY for %s (no weights)", args.model_id)
    conf = AutoConfig.from_pretrained(args.model_id)
    processor = AutoProcessor.from_pretrained(args.model_id)

    num_layers = int(conf.text_config.num_hidden_layers)
    cfg.resolve(num_layers)
    logger.info("Model depth=%d -> tap=%s (%s)", num_layers, cfg.tap_layers, cfg.policy.value)

    tok = processor.tokenizer
    image_id = int(getattr(conf, "image_token_id", QWEN3VL_IMAGE_TOKEN_ID))
    video_id = int(getattr(conf, "video_token_id", QWEN3VL_VIDEO_TOKEN_ID))
    close = tok.convert_tokens_to_ids("</think>")
    think_close_id = int(close) if isinstance(close, int) and close >= 0 else QWEN3VL_THINK_CLOSE_ID
    special_ids = torch.tensor(sorted(set(tok.all_special_ids)), dtype=torch.long)
    return _Models(
        None, processor, cfg.tap_layers, image_id, video_id, think_close_id, special_ids, dtype
    )


def build_prompt_inputs(m: Any, images: Any, prompt_text: str, variant: PromptVariant):
    """HF processor → (prompt_str for vLLM, HF prompt_token_ids, prompt_len, vis).

    ``images`` is a LIST of frames (length 1 for the single-frame variants). The text
    prompt drives vLLM generation (vLLM re-processes the image(s) itself). The
    tokenized HF ids + vision tensors drive the re-encode, so the cached hidden states
    use HF's exact image view — identical to ``extract_one``.
    """
    messages = build_messages(prompt_text, images, variant)
    prompt_str = m.processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = m.processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs.pop("token_type_ids", None)
    prompt_ids = inputs["input_ids"][0].tolist()
    # keep only the vision tensors needed for the re-encode forward
    vis = {
        k: inputs[k]
        for k in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
        if k in inputs
    }
    return prompt_str, prompt_ids, len(prompt_ids), vis


def reencode_to_record(
    m: Any,
    full_ids: Any,
    prompt_len: int,
    gen_len: int,
    vis: dict,
    args: argparse.Namespace,
    prompt_text: str,
) -> dict:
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
    if stage_mask is not None:
        record["stage_mask"] = stage_mask  # [T] int8; bit0=prefill view, bit1=postgen view
        record["two_stage"] = True
        record["prefill_tokens"] = args.prefill_tokens
        record["postgen_tokens"] = args.postgen_tokens
    if args.save_think_text:
        tok = m.processor.tokenizer
        record["think_text"] = tok.decode(ids[prompt_len:cut], skip_special_tokens=True)
        record["answer_text"] = tok.decode(ids[cut:], skip_special_tokens=True)
    return record


def _split_think_answer(m: Any, gen_ids: list[int]) -> tuple[str, str, bool]:
    """Decode a generation into (think_text, answer_text, answer_closed).

    Args:
        m: Loaded models/processor bundle.
        gen_ids: Generated token ids (no prompt).

    Returns:
        ``(think_text, answer_text, answer_closed)``. ``answer_closed`` is False when the
        generation never emitted ``</think>`` (truncated mid-reasoning, no committed plan).
    """
    tok = m.processor.tokenizer
    try:
        cut = len(gen_ids) - gen_ids[::-1].index(m.think_close_id)
        closed = True
    except ValueError:
        cut, closed = len(gen_ids), False
    return (
        tok.decode(gen_ids[:cut], skip_special_tokens=True),
        tok.decode(gen_ids[cut:], skip_special_tokens=True),
        closed,
    )


def phase_generate_only(args: Any, m: Any, rows: list, llm: Any, sampling: Any) -> None:
    """vLLM-only pass: generate each clip's plan and append its token ids to a JSONL.

    Only the generated ids (plus the decoded text, which is itself a deliverable) cross
    the phase boundary — the prompt ids and vision tensors are deterministic and get
    recomputed in ``phase_encode_only``, so nothing large is serialised.

    Args:
        args: Parsed CLI args.
        m: Processor-only bundle from ``load_processor_only``.
        rows: Selected dataset rows for this shard.
        llm: The vLLM engine.
        sampling: Sampling params (thinking budget already applied).
    """
    import json as _json
    from pathlib import Path

    out_jsonl = Path(args.gen_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Resume against EVERY jsonl in the directory, not just this shard's. The shard
    # count is an operational choice (a 4-way TP=2 layout may be swapped for an 8-way
    # TP=1 one mid-run), and the partitions then differ — scanning only our own file
    # would silently regenerate clips another layout already produced.
    done_videos: set[str] = set()
    if not args.overwrite:
        for path in sorted(out_jsonl.parent.glob("*.jsonl")):
            with path.open() as fh:
                for line in fh:
                    try:
                        done_videos.add(_json.loads(line)["video"])
                    except Exception:  # noqa: BLE001 - a torn last line must not block resume
                        continue
    todo = [r for r in rows if str(r[VBVR_VIDEO]) not in done_videos]
    logger.info(
        "GENERATE shard %d/%d: %d clips, %d already done, %d to go (batch=%d)",
        args.shard_index,
        args.num_shards,
        len(rows),
        len(done_videos),
        len(todo),
        args.batch_size,
    )

    done = failed = n_closed = n_trunc = 0
    t0 = time.time()
    fh = out_jsonl.open("a")
    try:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            prepared = []
            for row in batch:
                try:
                    frames = load_input_frames(
                        row, args.base_path, args.num_input_frames, args.frame_max_side
                    )
                    pstr, pid, plen, _vis = build_prompt_inputs(
                        m, frames, str(row[VBVR_PROMPT]), PromptVariant(args.prompt_variant)
                    )
                    mm_image = frames[0] if len(frames) == 1 else frames
                    prepared.append(
                        (row, plen, {"prompt": pstr, "multi_modal_data": {"image": mm_image}})
                    )
                except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the shard
                    failed += 1
                    logger.warning("prep FAILED %s (%s)", row.get(VBVR_VIDEO), exc)
            if not prepared:
                continue

            # One shared SamplingParams, exactly as the `both` path does. (A per-clip
            # seed derived from Python's hash() would NOT be reproducible: PYTHONHASHSEED
            # is randomised per process, so a resumed shard would sample differently.)
            outputs = llm.generate([p[2] for p in prepared], sampling, use_tqdm=False)

            for (row, plen, _req), out in zip(prepared, outputs):
                try:
                    comp = out.outputs[0]
                    gen_ids = list(comp.token_ids)
                    finish = getattr(comp, "finish_reason", None)
                    think_text, answer_text, closed = _split_think_answer(m, gen_ids)
                    fh.write(
                        _json.dumps(
                            {
                                "video": str(row[VBVR_VIDEO]),
                                "prompt": str(row[VBVR_PROMPT]),
                                "gen_ids": gen_ids,
                                "prompt_len": plen,
                                "finish_reason": finish,
                                "answer_closed": closed,
                                "think_chars": len(think_text),
                                "answer_text": answer_text,
                            }
                        )
                        + "\n"
                    )
                    done += 1
                    n_closed += bool(closed)
                    n_trunc += finish == "length"
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    logger.warning("gen FAILED %s (%s)", row.get(VBVR_VIDEO), exc)
            fh.flush()
            os.fsync(fh.fileno())

            rate = done / max(1e-9, time.time() - t0)
            remain = (len(todo) - done) / max(1e-9, rate) / 3600.0
            logger.info(
                "[gen %d/%d] done=%d fail=%d closed=%.0f%% trunc=%.0f%% | %.3f clips/s "
                "| shard ETA %.1f h",
                min(start + args.batch_size, len(todo)),
                len(todo),
                done,
                failed,
                100.0 * n_closed / max(1, done),
                100.0 * n_trunc / max(1, done),
                rate,
                remain,
            )
    finally:
        fh.close()
    logger.info(
        "=== GENERATE_SHARD_DONE %d/%d written=%d failed=%d closed=%.1f%% -> %s ===",
        args.shard_index,
        args.num_shards,
        done,
        failed,
        100.0 * n_closed / max(1, done),
        out_jsonl,
    )


def phase_encode_only(args: Any, m: Any, cfg: Any, rows: list) -> None:
    """HF-only pass: replay each generation through a teacher-forced forward → ``.pt``.

    Reads the phase-1 JSONL, recomputes the prompt ids and vision tensors from the same
    frame (deterministic), appends the stored generated ids, and runs the identical
    re-encode ``phase both`` would have run — so the caches are format-compatible.

    Frames are loaded from the ORIGINAL dataset row, looked up by video path — not from
    a dict rebuilt out of the JSONL. ``load_first_frame`` honours an optional
    ``first_frame`` column and silently falls back to decoding video frame 0 when it is
    absent, so a reconstructed row could feed phase 2 a *different image* than phase 1
    saw while the token count still matched, defeating the prompt_len check.

    Args:
        args: Parsed CLI args.
        m: Full model bundle from ``load_models``.
        cfg: Resolved tap config, stamped into each record.
        rows: The dataset rows, used to recover each clip's full record.
    """
    import json as _json
    from pathlib import Path

    import torch

    src = Path(args.gen_jsonl)
    if not src.exists():
        raise SystemExit(f"--gen-jsonl not found: {src} (run --phase generate first)")

    recs = []
    with src.open() as fh:
        for line in fh:
            try:
                recs.append(_json.loads(line))
            except Exception:  # noqa: BLE001 - tolerate a torn final line
                continue
    todo = [r for r in recs if args.overwrite or not cache_path_for(args.out, r["video"]).exists()]
    by_video = {str(r[VBVR_VIDEO]): r for r in rows}
    missing = [r["video"] for r in todo if r["video"] not in by_video]
    if missing:
        raise SystemExit(
            f"{len(missing)} generated clips are absent from the dataset rows "
            f"(e.g. {missing[0]}) — the metadata-csv does not match phase 1's."
        )
    logger.info(
        "ENCODE shard %d/%d: %d generations, %d need a cache",
        args.shard_index,
        args.num_shards,
        len(recs),
        len(todo),
    )

    done = failed = 0
    t0 = time.time()
    for i, rec in enumerate(todo):
        video_rel = rec["video"]
        try:
            row = by_video[video_rel]  # the ORIGINAL row (keeps any first_frame column)
            frames = load_input_frames(
                row, args.base_path, args.num_input_frames, args.frame_max_side
            )
            _pstr, pid, plen, vis = build_prompt_inputs(
                m, frames, rec["prompt"], PromptVariant(args.prompt_variant)
            )
            if plen != rec["prompt_len"]:
                # Deterministic prompts are the whole premise of the split; a mismatch
                # means the processor or the frame changed between phases.
                raise ValueError(f"prompt_len drift: gen={rec['prompt_len']} encode={plen}")
            gen_ids = rec["gen_ids"]
            full_ids = torch.tensor(pid + gen_ids, dtype=torch.long, device=m.model.device)
            with torch.inference_mode():
                record = reencode_to_record(
                    m, full_ids, plen, len(gen_ids), vis, args, rec["prompt"]
                )
            record["config"] = cfg.to_dict()
            record["video"] = video_rel
            record["finish_reason"] = rec.get("finish_reason")
            record["thinking_budget"] = args.thinking_budget
            record["num_input_frames"] = args.num_input_frames
            out_path = cache_path_for(args.out, video_rel)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".pt.tmp")
            torch.save(record, tmp)
            tmp.rename(out_path)
            done += 1
        except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the shard
            failed += 1
            logger.warning("encode FAILED %s (%s)", video_rel, exc)
        if (i + 1) % 50 == 0:
            rate = done / max(1e-9, time.time() - t0)
            logger.info(
                "[enc %d/%d] done=%d fail=%d | %.3f clips/s | shard ETA %.1f h",
                i + 1,
                len(todo),
                done,
                failed,
                rate,
                (len(todo) - done) / max(1e-9, rate) / 3600.0,
            )
    logger.info(
        "=== ENCODE_SHARD_DONE %d/%d cached=%d failed=%d -> %s ===",
        args.shard_index,
        args.num_shards,
        done,
        failed,
        args.out,
    )


def main() -> None:
    """Extract + cache VLM features for the selected VBVR shard, via vLLM generation."""
    from pathlib import Path

    import torch

    args = parse_args()
    args.parquet = Path(args.parquet) if args.parquet else None
    args.metadata_csv = Path(args.metadata_csv) if args.metadata_csv else None
    args.base_path = Path(args.base_path)
    args.out = Path(args.out)
    if (args.parquet is None) == (args.metadata_csv is None):
        raise SystemExit("pass exactly one of --parquet or --metadata-csv")

    cfg = TapConfig(
        model_id=args.model_id,
        prompt_variant=PromptVariant(args.prompt_variant),
        policy=TapPolicy(args.tap_policy),
        layer_count=args.tap_count,
        max_think_tokens=args.max_think_tokens,
        pool=args.pool,
        dtype=args.dtype,
    )
    if args.phase == "encode":
        # The encode phase is partitioned by its SLICE FILE, not by row striding: the
        # slice is built from the union of phase-1 jsonls (whose shard layout may differ
        # from this job's). Letting select_rows also stride would hand shard i the rows
        # [i::N] while its slice holds a different Nth, so almost every lookup would miss.
        # Rows here are only a lookup table, so take them ALL.
        shard_i, shard_n = args.shard_index, args.num_shards
        args.shard_index, args.num_shards = 0, 1
        rows = select_rows(args)
        args.shard_index, args.num_shards = shard_i, shard_n
    else:
        rows = select_rows(args)
    if not rows:
        logger.warning("No clips selected; nothing to do.")
        return

    if args.phase != "both" and not args.gen_jsonl:
        raise SystemExit("--gen-jsonl is required unless --phase both")

    # PHASE SPLIT for models that cannot co-host vLLM + the HF re-encode (32B).
    if args.phase == "generate":
        m = load_processor_only(args, cfg)  # no weights -> vLLM gets the whole card
        llm, sampling, _ = build_llm_and_sampling(args)
        args.out.mkdir(parents=True, exist_ok=True)
        phase_generate_only(args, m, rows, llm, sampling)
        return
    if args.phase == "encode":
        m = load_models(args, cfg)  # HF only; no vLLM in this process
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "extract_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        phase_encode_only(args, m, cfg, rows)
        return

    # vLLM FIRST (it profiles free GPU memory at startup), then the HF model.
    llm, sampling, budget_on = build_llm_and_sampling(args)
    m = load_models(args, cfg)  # HF re-encode model + processor + resolved tap layers

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "extract_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    # rows still needing a cache (resume-safe)
    todo = [
        r
        for r in rows
        if args.overwrite or not cache_path_for(args.out, str(r[VBVR_VIDEO])).exists()
    ]
    logger.info(
        "shard %d/%d: %d clips, %d need extraction (batch=%d)",
        args.shard_index,
        args.num_shards,
        len(rows),
        len(todo),
        args.batch_size,
    )

    done = failed = 0
    n_closed = 0  # generations that emitted </think> (have a committed plan)
    n_len_trunc = 0  # generations that hit max_tokens (finish_reason == "length")
    logged = False
    t0 = time.time()
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start : start + args.batch_size]
        prepared = []  # (row, prompt_ids, prompt_len, vis, request)
        for row in batch:
            try:
                frames = load_input_frames(
                    row, args.base_path, args.num_input_frames, args.frame_max_side
                )
                pstr, pid, plen, vis = build_prompt_inputs(
                    m, frames, str(row[VBVR_PROMPT]), cfg.prompt_variant
                )
                # vLLM: single image for N==1 (unchanged), list of frames for N>1.
                mm_image = frames[0] if len(frames) == 1 else frames
                req = {"prompt": pstr, "multi_modal_data": {"image": mm_image}}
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
                comp = out.outputs[0]
                gen_ids = list(comp.token_ids)
                finish_reason = getattr(comp, "finish_reason", None)
                if not logged:
                    logger.info(
                        "token counts: HF prompt=%d (cache image view), vLLM prompt=%d "
                        "(its own image proc), gen=%d, finish=%s",
                        plen,
                        len(out.prompt_token_ids or []),
                        len(gen_ids),
                        finish_reason,
                    )
                    logged = True
                full_ids = torch.tensor(pid + gen_ids, dtype=torch.long, device=m.model.device)
                with torch.inference_mode():
                    record = reencode_to_record(
                        m, full_ids, plen, len(gen_ids), vis, args, str(row[VBVR_PROMPT])
                    )
                record["config"] = cfg.to_dict()
                record["video"] = video_rel
                record["finish_reason"] = finish_reason  # "stop"=natural EOS, "length"=truncated
                record["thinking_budget"] = args.thinking_budget
                record["num_input_frames"] = args.num_input_frames  # >1 => OBSERVED_MOTION ceiling
                out_path = cache_path_for(args.out, video_rel)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_suffix(".pt.tmp")
                torch.save(record, tmp)
                tmp.rename(out_path)
                done += 1
                if record.get("answer_closed"):
                    n_closed += 1
                if finish_reason == "length":
                    n_len_trunc += 1
            except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the shard
                failed += 1
                logger.warning("extract FAILED %s (%s)", video_rel, exc)

        rate = done / max(1e-9, time.time() - t0)
        # closed% = emitted </think> (committed plan); len-trunc% = hit max_tokens.
        logger.info(
            "[%d/%d] done=%d fail=%d | closed=%d/%d (%.0f%%) len-trunc=%d (%.0f%%) "
            "| %.3f clips/s (%.0f/hr)",
            min(start + args.batch_size, len(todo)),
            len(todo),
            done,
            failed,
            n_closed,
            done,
            100.0 * n_closed / max(1, done),
            n_len_trunc,
            100.0 * n_len_trunc / max(1, done),
            rate,
            rate * 3600,
        )

    elapsed = time.time() - t0
    rate = done / max(1e-9, elapsed)
    logger.info(
        "DONE shard %d/%d: extracted=%d failed=%d -> %s",
        args.shard_index,
        args.num_shards,
        done,
        failed,
        args.out,
    )
    logger.info(
        "SUMMARY budget=%d max_new=%d | closed(</think>)=%d/%d (%.1f%%) | "
        "len-truncated=%d/%d (%.1f%%) | %.3f clips/s | 100k ETA≈%.1f h (this shard's rate)",
        args.thinking_budget,
        args.max_new_tokens,
        n_closed,
        done,
        100.0 * n_closed / max(1, done),
        n_len_trunc,
        done,
        100.0 * n_len_trunc / max(1, done),
        rate,
        (99958 / max(1e-9, rate)) / 3600.0,
    )


if __name__ == "__main__":
    main()
