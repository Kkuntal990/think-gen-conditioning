#!/usr/bin/env python
"""Answer-text solve-rate test (THROWAWAY): does the FROZEN VLM *know* the answer?

Motivation. Every prior probe trained a small read-out that maps Qwen hidden states
into a FOREIGN target space (DINOv2/SigLIP) on ~100-500 samples. A null there conflates
three things: (a) the VLM never computed the answer, (b) the answer is there but not
linearly decodable, (c) the cross-encoder map / sample size is too weak. This test
removes (b) and (c) entirely by scoring the VLM's OWN OUTPUT (natural-language answer),
never its hidden states — so it asks the clean question: *does the frozen VLM, from the
first frame + task, produce text that correctly specifies the final scene / the change?*

Pipeline (deployable: the VLM sees ONLY the first frame):
  1. GENERATE (vLLM, frozen Qwen3-VL-8B-Thinking, reuses build_llm_and_sampling +
     build_messages so it is identical to every prior cache):
       * endstate  = ENDSTATE prompt -> committed predicted FINAL-state caption
       * describe  = DESCRIPTION prompt -> caption of the FIRST frame (the BASELINE:
                     "pure observation, no prediction")
  2. TIER 1 — SigLIP alignment (no judge, ONE shared text-image space = the SAME
     google/siglip-base-patch16-224 that made the cached first_siglip/final_siglip;
     no cross-encoder mismatch, no trained probe). All metrics incremental/contrastive
     so a near-static scene cannot fake a pass:
       * dir_delta   = mean cos(t_endstate, final) - cos(t_endstate, first)   (>0 => the
                       prediction points at the FINAL frame more than the first)
       * pred_minus_obs = dir_delta(endstate) - dir_delta(describe)  (what PREDICTING
                       added over DESCRIBING — the true incremental)
       * retrieval   = does t_endstate,i retrieve the correct final_i (top1/top5) among
                       all clips, and above using first_i as the query? (clip-specific)
       * matched vs mismatched + label-shuffle null; split-wise (ID vs OOD).
  3. TIER 2 — VLM judge (gold): show a judge (same model) the FIRST + ACTUAL FINAL frame
     (labeled) + the predicted endstate caption; score 0-100 how well it matches the
     final, crediting correct CHANGES and penalising restatement of the first frame.
     Both frames given => this is IDP/VERIFICATION (the easy direction VLMs are reliable
     at, 2506.06006), unlike the prediction itself. Caveat: same model family as the
     predictor; the both-frames-given setup makes it a much easier task than prediction,
     limiting self-preference bias.

Decision:
  * predictions beat first-frame / describe-baseline / null (Tier 1) AND judge confirms
    -> the frozen VLM KNOWS the change; the read-out was the wall -> train a connector.
  * they don't -> the frozen VLM's output does not capture the change -> fine-tune the
    VLM or add observation (goal-image); a frozen read-out cannot help.

Reuses the ALREADY-CACHED first_siglip/final_siglip in the out-dir (no image re-encode).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "decodability_probe"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(_HERE)), "scripts", "data"))
import data_io  # noqa: E402
import encode_targets  # noqa: E402

# reuse the extractor's battle-tested vLLM+thinking-budget builder (identical to caches)
from extract_vlm_features_vllm import build_llm_and_sampling  # noqa: E402

from think_gen.conditioning import PromptVariant, build_messages  # noqa: E402

SEED = 0
N_SHUFFLE = 20
JUDGE_MAX = 100.0


# --------------------------------------------------------------------------- #
# text helpers
# --------------------------------------------------------------------------- #
def _answer_after_think(text: str) -> str:
    """Committed answer = everything after the LAST </think> (else the whole text)."""
    i = text.rfind("</think>")
    return (text[i + len("</think>") :] if i >= 0 else text).strip()


def _final_state_caption(answer: str, variant: str) -> str:
    """Extract the most final-state-descriptive slice for SigLIP (64-token cap).

    ENDSTATE emits 'FINAL FRAME: ... KEY STEPS: ... SUMMARY: ...'. The SUMMARY (a single
    compressed final-state sentence) is the ideal SigLIP caption; fall back to the FINAL
    FRAME section, then the whole answer. DESCRIPTION is already a short scene caption.
    """
    if variant == PromptVariant.DESCRIPTION.value:
        return answer
    m = re.search(r"summary\s*[:\-]?\s*(.+)", answer, flags=re.IGNORECASE | re.DOTALL)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = re.search(
        r"final frame\s*[:\-]?\s*(.+?)(?:key steps|$)", answer, flags=re.IGNORECASE | re.DOTALL
    )
    if m and m.group(1).strip():
        return m.group(1).strip()
    return answer


def _parse_score(text: str) -> float | None:
    """Last integer/float in [0,100] from the judge output -> [0,1] (None if unparseable)."""
    ans = _answer_after_think(text) or text
    nums = re.findall(r"\d+(?:\.\d+)?", ans)
    for n in reversed(nums):
        v = float(n)
        if 0.0 <= v <= JUDGE_MAX:
            return v / JUDGE_MAX
    return None


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _unit(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)


def _cos(a, b):
    return (_unit(a) * _unit(b)).sum(1)


def _retrieval(T, F):
    """top1/top5 of the correct final frame when querying with text T over all finals F."""
    sim = _unit(T) @ _unit(F).T
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) for i in range(n)])
    return float((ranks == 0).mean()), float((ranks < 5).mean()), 1.0 / n, min(5.0, n) / n


def _tier1(t_end, t_desc, first, final, splits, rng):
    rows = {}
    for ds in ["ALL"] + sorted(np.unique(splits).tolist()):
        m = np.ones(len(splits), bool) if ds == "ALL" else (splits == ds)
        te, td, fi, fn = t_end[m], t_desc[m], first[m], final[m]
        d_end = float((_cos(te, fn) - _cos(te, fi)).mean())
        d_desc = float((_cos(td, fn) - _cos(td, fi)).mean())
        # matched vs mismatched (endstate text vs finals)
        Tn, Fn = _unit(te), _unit(fn)
        sim = Tn @ Fn.T
        n = sim.shape[0]
        matched = float(np.diag(sim).mean())
        off = sim[~np.eye(n, dtype=bool)].reshape(n, n - 1) if n > 1 else np.zeros((n, 0))
        mismatched = float(off.mean()) if n > 1 else float("nan")
        t1, t5, ch1, ch5 = _retrieval(te, fn)
        f1, f5, _, _ = _retrieval(fi, fn)  # first-frame-as-query baseline
        # label-shuffle null on the headline dir_delta(endstate)
        nulls = []
        for _ in range(N_SHUFFLE):
            p = rng.permutation(n)
            nulls.append(float((_cos(te[p], fn) - _cos(te[p], fi)).mean()))
        rows[ds] = {
            "n": n,
            "dir_delta_endstate": d_end,
            "dir_delta_describe": d_desc,
            "pred_minus_obs": d_end - d_desc,
            "matched_cos": matched,
            "mismatched_cos": mismatched,
            "matched_minus_mismatched": matched - mismatched,
            "retr_top1_text": t1,
            "retr_top5_text": t5,
            "retr_top1_first": f1,
            "retr_top5_first": f5,
            "chance_top1": ch1,
            "chance_top5": ch5,
            "shuffle_p95": float(np.percentile(nulls, 95)),
            "beats_null": bool(d_end > np.percentile(nulls, 95)),
        }
    return rows


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
def _last_frame(video_path):
    import imageio.v2 as imageio
    from PIL import Image

    reader = imageio.get_reader(str(video_path), "ffmpeg")
    last = None
    try:
        for fr in reader:
            last = fr
    finally:
        reader.close()
    return Image.fromarray(last).convert("RGB") if last is not None else None


def _generate(llm, sampling, processor, reqs, chunk=64):
    """reqs: list of (prompt_str, [pil,...]); returns list of raw generated text."""
    out_text = []
    for s in range(0, len(reqs), chunk):
        batch = reqs[s : s + chunk]
        payload = [{"prompt": p, "multi_modal_data": {"image": imgs}} for p, imgs in batch]
        outs = llm.generate(payload, sampling, use_tqdm=False)
        out_text.extend(o.outputs[0].text for o in outs)
        print(f"[solve] generated {min(s + chunk, len(reqs))}/{len(reqs)}", flush=True)
    return out_text


def _chat(processor, prompt_text, images, variant):
    msgs = build_messages(prompt_text, images, variant)
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _judge_prompt(processor, first_img, final_img, prompt_text, pred):
    system = (
        "You are a strict visual evaluator. You are shown TWO frames from one video: "
        "image 1 is the FIRST frame and image 2 is the ACTUAL FINAL frame. Another model, "
        "seeing ONLY the first frame, predicted how the scene would end. Judge how well the "
        "prediction matches the ACTUAL final frame, rewarding correctly predicted CHANGES "
        "from the first frame and penalising mere restatement of the first frame."
    )
    user = (
        f"Task context: {prompt_text}\n"
        f'PREDICTED final state (model saw only the first frame): "{pred}"\n'
        "Score from 0 to 100 how accurately the prediction matches the ACTUAL final frame "
        "(image 2), especially the changes from image 1. Reply with ONLY an integer 0-100."
    )
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": first_img},
                {"type": "image", "image": final_img},
                {"type": "text", "text": user},
            ],
        },
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="answer-text solve-rate (throwaway)")
    ap.add_argument("--out-dir", required=True, help="dir with targets.npz + baseline_inputs.npz")
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", default=data_io.DEFAULT_CACHE_ROOT)
    ap.add_argument("--label", default="solve_rate")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-limit", type=int, default=0, help="cap judged clips (0=all)")
    # model / vLLM (mirror the extractor so generation matches the caches)
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Thinking")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--thinking-budget", type=int, default=512)
    ap.add_argument("--reasoning-parser", default="qwen3")
    ap.add_argument(
        "--reasoning-end-str",
        default="I have to give the solution based on the thinking directly now.</think>",
    )
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.80)
    ap.add_argument("--vllm-max-model-len", type=int, default=8192)
    ap.add_argument("--vllm-max-num-seqs", type=int, default=32)
    # judge needs 2 images/prompt; endstate/describe use 1 (<= limit) -> build for 2.
    ap.add_argument("--num-input-frames", type=int, default=2)
    args = ap.parse_args()

    from PIL import Image
    from transformers import AutoProcessor

    print(f"[solve] {args.label} out_dir={args.out_dir}", flush=True)
    T = np.load(os.path.join(args.out_dir, "targets.npz"), allow_pickle=True)
    B = np.load(os.path.join(args.out_dir, "baseline_inputs.npz"), allow_pickle=True)
    ids = [str(x) for x in T["clip_ids"]]
    if [str(x) for x in B["clip_ids"]] != ids:
        raise SystemExit("targets/baseline clip order mismatch")
    final_sig = np.asarray(T["final_siglip"]).astype(np.float32)
    first_sig = np.asarray(B["first_siglip"]).astype(np.float32)

    clips = data_io.list_clips(args.gt_base, args.cache_root, require_cache=False, require_gt=True)
    id2clip = {c.clip_id: c for c in clips}
    keep = [i for i, cid in enumerate(ids) if cid in id2clip]
    if args.limit:
        keep = keep[: args.limit]
    ids = [ids[i] for i in keep]
    final_sig, first_sig = final_sig[keep], first_sig[keep]
    order = [id2clip[cid] for cid in ids]
    prompts = [c.read_prompt() for c in order]
    splits = np.array([cid.split("/")[0] for cid in ids])
    N = len(ids)
    print(
        f"[solve] {N} clips; splits={dict(zip(*np.unique(splits, return_counts=True)))}", flush=True
    )

    first_imgs = [Image.open(c.first_frame).convert("RGB") for c in order]

    llm, sampling, budgeted = build_llm_and_sampling(args)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    print(f"[solve] vLLM ready (thinking_budget fired={budgeted})", flush=True)

    # ---- generate endstate (predicted final) + describe (first-frame baseline) ---- #
    t0 = time.time()
    end_reqs = [
        (_chat(processor, p, [im], PromptVariant.ENDSTATE), [im])
        for p, im in zip(prompts, first_imgs)
    ]
    desc_reqs = [
        (_chat(processor, p, [im], PromptVariant.DESCRIPTION), [im])
        for p, im in zip(prompts, first_imgs)
    ]
    end_raw = _generate(llm, sampling, processor, end_reqs)
    desc_raw = _generate(llm, sampling, processor, desc_reqs)
    end_ans = [_answer_after_think(t) for t in end_raw]
    desc_ans = [_answer_after_think(t) for t in desc_raw]
    end_cap = [_final_state_caption(a, PromptVariant.ENDSTATE.value) for a in end_ans]
    desc_cap = [_final_state_caption(a, PromptVariant.DESCRIPTION.value) for a in desc_ans]
    print(
        f"[solve] generation done ({time.time() - t0:.0f}s); example endstate cap: "
        f"{end_cap[0][:160]!r}",
        flush=True,
    )

    # ---- tier 1: SigLIP (same encoder that made the cached embeddings) ---- #
    enc = encode_targets.Encoders(device="cuda")
    t_end = enc.siglip_text(end_cap).astype(np.float32)
    t_desc = enc.siglip_text(desc_cap).astype(np.float32)
    rng = np.random.default_rng(SEED)
    tier1 = _tier1(t_end, t_desc, first_sig, final_sig, splits, rng)
    print("\n===== TIER 1 (SigLIP) =====", flush=True)
    for ds, r in tier1.items():
        print(
            f"  {ds:16s} n={r['n']:4d} dir_delta_end={r['dir_delta_endstate']:+.4f} "
            f"pred-obs={r['pred_minus_obs']:+.4f} m-mm={r['matched_minus_mismatched']:+.4f} "
            f"retr@1 text={r['retr_top1_text']:.3f} first={r['retr_top1_first']:.3f} "
            f"chance={r['chance_top1']:.3f} beats_null={r['beats_null']}",
            flush=True,
        )

    results = {"label": args.label, "n_clips": N, "budgeted": bool(budgeted), "tier1_siglip": tier1}
    with open(os.path.join(args.out_dir, "solve_rate_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    # persist generations for inspection / re-scoring
    with open(os.path.join(args.out_dir, "solve_rate_generations.json"), "w") as f:
        json.dump(
            [
                {
                    "clip_id": c,
                    "split": s,
                    "endstate_answer": ea,
                    "endstate_caption": ec,
                    "describe_answer": da,
                }
                for c, s, ea, ec, da in zip(ids, splits.tolist(), end_ans, end_cap, desc_ans)
            ],
            f,
            indent=2,
        )
    print(f"[solve] wrote tier1 -> {args.out_dir}/solve_rate_results.json", flush=True)

    # ---- tier 2: VLM judge (both frames given => verification) ---- #
    if not args.no_judge:
        jidx = list(range(N)) if args.judge_limit <= 0 else list(range(min(args.judge_limit, N)))
        print(f"\n[solve] judging {len(jidx)} clips (extracting final frames) ...", flush=True)
        jreqs, ok_idx = [], []
        for i in jidx:
            ff = _last_frame(order[i].video)
            if ff is None:
                continue
            jreqs.append(
                (
                    _judge_prompt(processor, first_imgs[i], ff, prompts[i], end_cap[i]),
                    [first_imgs[i], ff],
                )
            )
            ok_idx.append(i)
        jraw = _generate(llm, sampling, processor, jreqs)
        scores = [_parse_score(t) for t in jraw]
        valid = [(i, s) for i, s in zip(ok_idx, scores) if s is not None]
        judge = {}
        if valid:
            vi = np.array([i for i, _ in valid])
            vs = np.array([s for _, s in valid])
            vsplit = splits[vi]
            for ds in ["ALL"] + sorted(np.unique(vsplit).tolist()):
                mm = np.ones(len(vs), bool) if ds == "ALL" else (vsplit == ds)
                judge[ds] = {
                    "n": int(mm.sum()),
                    "mean_score": float(vs[mm].mean()),
                    "frac_ge_0.6": float((vs[mm] >= 0.6).mean()),
                    "frac_ge_0.8": float((vs[mm] >= 0.8).mean()),
                }
        judge["parse_fail"] = int(sum(1 for s in scores if s is None))
        results["tier2_judge"] = judge
        with open(os.path.join(args.out_dir, "solve_rate_results.json"), "w") as f:
            json.dump(results, f, indent=2, default=float)
        print("\n===== TIER 2 (VLM judge) =====", flush=True)
        for ds, r in judge.items():
            if ds == "parse_fail":
                continue
            print(
                f"  {ds:16s} n={r['n']:4d} mean={r['mean_score']:.3f} "
                f"frac>=0.6={r['frac_ge_0.6']:.3f} frac>=0.8={r['frac_ge_0.8']:.3f}",
                flush=True,
            )
        print(f"  judge parse_fail={judge['parse_fail']}", flush=True)

    print(f"\n[solve] SOLVE_RATE_DONE -> {args.out_dir}/solve_rate_results.json", flush=True)


if __name__ == "__main__":
    main()
