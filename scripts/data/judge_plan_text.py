#!/usr/bin/env python
"""Judge the FACTUAL CORRECTNESS of generated plan text against the real final frame.

Why this exists. The SigLIP `dir_delta` check (`check_plan_text.py`) proved the plan text
is non-degenerate and clip-specific, but a hand-inspection showed it is BLIND to
correctness: the O-24 domino family scored the HIGHEST dir_delta of all 100 families
(+0.1247) while its prediction was flatly wrong (said the chain stops at domino 7; ground
truth is domino 2). SigLIP rewards naming the right KIND of final frame — a green circle,
red "TOO FAR!" text, red dominoes — and cannot encode "7 != 2". Conversely G-11 round-trips
score ~0 while being correct, because their final frame equals their first.

So a correctness signal has to come from a judge that SEES the actual final frame. That is
what this does, reusing the Tier-2 protocol validated in the answer-text solve-rate test
(judge sees first + actual final frame + the prediction; scores 0-100). Both frames given
makes this an inverse/verification task, the direction VLMs are reliable at (arXiv:2506.06006),
unlike the forward prediction being judged.

Output is a per-clip accuracy score, which is what the literature says to use as a
CONDITIONING TAG rather than a filter (CAD arXiv:2405.20324; Korbak arXiv:2302.08582;
SDXL micro-conditioning arXiv:2307.01952 all beat filtering head-to-head). Our ~25% error
rate is well past the <=7.5% benign-noise band (arXiv:2405.20494), so tagging (or filtering)
is mandatory, not optional.

Sampling is STRATIFIED BY FAMILY (``--per-family``) because the evidence so far says quality
is strongly family-dependent; a uniform sample would leave small families unmeasured.

CAVEAT (stated in the output manifest): the judge is the same model family as the planner,
so self-preference bias is possible. It is mitigated, not eliminated, by the judge having
both frames — a much easier task than the prediction. Treat absolute scores as optimistic
and rank/relative ordering as the trustworthy part.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from extract_vlm_features_vllm import _QWEN_BRIDGE, build_llm_and_sampling  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

JUDGE_MAX = 100.0

JUDGE_SYSTEM = (
    "You are a strict visual evaluator. You are shown TWO frames from one video: image 1 is "
    "the FIRST frame and image 2 is the ACTUAL FINAL frame. Another model, seeing ONLY the "
    "first frame, predicted how the scene would end. Judge how well that prediction matches "
    "the ACTUAL final frame. Be strict about FACTUAL SPECIFICS — the identity, count, index, "
    "position and colour of objects. A prediction that describes the right KIND of scene but "
    "names the wrong object, wrong count, wrong index or wrong colour is WRONG and must score "
    "below 40. Reward correctly predicted CHANGES from image 1; give no credit for merely "
    "restating what is already visible in image 1."
)
JUDGE_USER = (
    "Task context: {prompt}\n"
    'PREDICTED final state (the model saw ONLY the first frame): "{pred}"\n'
    "Compare the prediction against the ACTUAL final frame (image 2). Score 0-100:\n"
    "  90-100 = every specific is correct\n"
    "  60-89  = the main outcome is right but a minor detail is wrong\n"
    "  40-59  = partially right; an important specific is wrong\n"
    "  0-39   = a key specific (which object/count/index/colour) is wrong, or it merely\n"
    "           restates the first frame\n"
    "Reply with ONLY an integer 0-100."
)


def parse_args() -> argparse.Namespace:
    """Parse CLI args (generation knobs mirror the validated solve-rate judge)."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text-dir", required=True, help="dir of shard-*.jsonl from generate_plan_text")
    p.add_argument("--base-path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-family", type=int, default=80, help="stratified sample per family")
    p.add_argument("--field", default="caption", choices=["caption", "answer_text"])
    # A judge prompt must never be unbounded. With the thinking budget OFF, clips whose
    # trace never closes fall back to "answer = the whole generation" (up to 75k chars
    # observed), which overflows the judge's context and kills the run mid-way. Truncate
    # defensively and record that we did.
    p.add_argument("--pred-max-chars", type=int, default=2000)
    p.add_argument(
        "--skip-unclosed",
        action="store_true",
        help="skip clips whose </think> never closed (their 'answer' is raw reasoning, not "
        "a prediction, so judging it measures nothing)",
    )
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--decode-workers", type=int, default=12)
    p.add_argument("--frame-max-side", type=int, default=512, help="downscale frames (2/prompt)")
    p.add_argument("--seed", type=int, default=0)
    # model / vLLM
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Thinking")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--thinking-budget", type=int, default=256, help="judge only emits an int")
    p.add_argument("--reasoning-parser", default="qwen3")
    p.add_argument("--reasoning-end-str", default=_QWEN_BRIDGE)
    p.add_argument("--vllm-gpu-mem", type=float, default=0.75)
    p.add_argument("--vllm-max-model-len", type=int, default=8192)
    p.add_argument("--vllm-max-num-seqs", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-input-frames", type=int, default=2)  # sizes limit_mm_per_prompt
    return p.parse_args()


def load_records(text_dir: Path) -> list[dict]:
    """Load all generated records from the shard JSONLs."""
    recs: list[dict] = []
    for path in sorted(text_dir.glob("shard-*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    recs.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue
    return recs


def stratified(recs: list[dict], per_family: int, seed: int) -> list[dict]:
    """Sample up to ``per_family`` records from each generator family, deterministically."""
    byfam: dict[str, list[dict]] = {}
    for r in recs:
        byfam.setdefault(str(r.get("video", "")).split("/")[0], []).append(r)
    rng = random.Random(seed)
    out: list[dict] = []
    for fam in sorted(byfam):
        pool = sorted(byfam[fam], key=lambda r: r["video"])
        out.extend(pool if len(pool) <= per_family else rng.sample(pool, per_family))
    out.sort(key=lambda r: r["video"])
    return out


def first_last(base_path: Path, video: str, max_side: int):
    """Decode (first, last) frames as PIL RGB, downscaled; (None, None) on failure."""
    import imageio.v2 as imageio
    from PIL import Image

    try:
        reader = imageio.get_reader(str(base_path / video), "ffmpeg")
    except Exception as exc:  # noqa: BLE001
        logger.warning("open failed %s: %s", video, exc)
        return None, None
    first = last = None
    try:
        for i, fr in enumerate(reader):
            if i == 0:
                first = fr
            last = fr
    except Exception as exc:  # noqa: BLE001
        logger.warning("decode failed %s: %s", video, exc)
    finally:
        reader.close()
    if first is None or last is None:
        return None, None

    def _prep(arr):
        im = Image.fromarray(arr).convert("RGB")
        if max_side and max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))))
        return im

    return _prep(first), _prep(last)


def parse_score(text: str) -> float | None:
    """Last integer in [0,100] after the final </think>, normalised to [0,1]."""
    i = text.rfind("</think>")
    ans = (text[i + len("</think>") :] if i >= 0 else text).strip()
    for n in reversed(re.findall(r"\d+(?:\.\d+)?", ans)):
        v = float(n)
        if 0.0 <= v <= JUDGE_MAX:
            return v / JUDGE_MAX
    return None


def done_keys(path: Path) -> set[str]:
    """Videos already judged in this shard (resume support)."""
    if not path.is_file():
        return set()
    keys: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                keys.add(json.loads(line)["video"])
            except Exception:  # noqa: BLE001
                continue
    return keys


def main() -> None:
    """Judge this shard's slice of the stratified sample, appending resumably."""
    args = parse_args()
    base_path, out_dir = Path(args.base_path), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"judge-{args.shard_index:03d}-of-{args.num_shards:03d}.jsonl"

    recs = load_records(Path(args.text_dir))
    sample = stratified(recs, args.per_family, args.seed)
    mine = sample[args.shard_index :: args.num_shards]
    already = set() if args.overwrite else done_keys(shard_path)
    todo = [r for r in mine if r["video"] not in already]
    logger.info(
        "loaded %d recs; stratified sample %d (per_family=%d); shard %d/%d -> %d mine, %d todo",
        len(recs),
        len(sample),
        args.per_family,
        args.shard_index,
        args.num_shards,
        len(mine),
        len(todo),
    )
    if not todo:
        print(f"=== JUDGE_SHARD_DONE {shard_path} (0 new) ===", flush=True)
        return

    from transformers import AutoProcessor

    llm, sampling, budgeted = build_llm_and_sampling(args)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    logger.info("vLLM ready (thinking_budget fired=%s)", budgeted)

    def _chat(prompt_text: str, pred: str, imgs: list[Any]) -> str:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": JUDGE_SYSTEM}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": imgs[0]},
                    {"type": "image", "image": imgs[1]},
                    {"type": "text", "text": JUDGE_USER.format(prompt=prompt_text, pred=pred)},
                ],
            },
        ]
        return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    mode = "w" if args.overwrite else "a"
    n_ok = n_fail = n_unparsed = n_truncated = n_unclosed_skipped = 0
    t0 = time.time()
    with (
        ThreadPoolExecutor(max_workers=args.decode_workers) as pool,
        open(shard_path, mode, encoding="utf-8") as sink,
    ):
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            frames = list(
                pool.map(lambda r: first_last(base_path, r["video"], args.frame_max_side), batch)
            )
            payload, kept = [], []
            for r, (a, b) in zip(batch, frames):
                if a is None:
                    n_fail += 1
                    continue
                if args.skip_unclosed and not r.get("answer_closed", True):
                    n_unclosed_skipped += 1
                    continue
                pred = (r.get(args.field) or "").strip()
                if not pred:
                    n_fail += 1
                    continue
                if len(pred) > args.pred_max_chars:
                    pred = pred[: args.pred_max_chars].rsplit(" ", 1)[0]
                    n_truncated += 1
                payload.append(
                    {
                        "prompt": _chat(r.get("prompt", ""), pred, [a, b]),
                        "multi_modal_data": {"image": [a, b]},
                    }
                )
                kept.append(r)
            if not payload:
                continue
            outs = llm.generate(payload, sampling, use_tqdm=False)
            for r, o in zip(kept, outs):
                s = parse_score(o.outputs[0].text)
                if s is None:
                    n_unparsed += 1
                sink.write(
                    json.dumps(
                        {
                            "video": r["video"],
                            "family": str(r["video"]).split("/")[0],
                            "score": s,
                            "judged_field": args.field,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_ok += 1
            sink.flush()
            done = start + len(batch)
            rate = n_ok / max(1e-6, time.time() - t0)
            logger.info(
                "%d/%d judged=%d failed=%d unparsed=%d (%.2f/s, ETA %.0f min)",
                done,
                len(todo),
                n_ok,
                n_fail,
                n_unparsed,
                rate,
                (len(todo) - done) / max(1e-6, rate) / 60.0,
            )

    with open(out_dir / f"manifest-judge-{args.shard_index:03d}.json", "w") as f:
        json.dump(
            {
                "model_id": args.model_id,
                "judged_field": args.field,
                "per_family": args.per_family,
                "sample_size": len(sample),
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "n_judged": n_ok,
                "n_failed": n_fail,
                "n_unparsed": n_unparsed,
                "thinking_budget": args.thinking_budget,
                "budget_fired": bool(budgeted),
                "frame_max_side": args.frame_max_side,
                "caveat": "judge is the same model family as the planner; both-frames-given makes "
                "this an easier verification task, which mitigates but does not eliminate "
                "self-preference bias. Trust relative ordering over absolute scores.",
            },
            f,
            indent=2,
        )
    logger.info(
        "shard done: judged=%d failed=%d unparsed=%d in %.1f min",
        n_ok,
        n_fail,
        n_unparsed,
        (time.time() - t0) / 60.0,
    )
    print(f"=== JUDGE_SHARD_DONE {shard_path} ({n_ok} new) ===", flush=True)


if __name__ == "__main__":
    main()
