#!/usr/bin/env python
"""Quality-check generated plan text on a random sample of TRAINING clips.

Run this mid-extraction (owner: after ~50k clips) to catch a systematically bad
generation BEFORE the whole 100k set is spent and before anything is trained on it.

Two independent checks, both on the SAME random sample:

1. DEGENERACY (free, no GPU maths): empty/short answers, ``answer_closed`` rate (a
   trace that never closed has no committed answer span), duplicate/boilerplate
   captions (the classic mode-collapse failure — the VLM emitting one generic
   sentence for every clip), token-length distribution, per-generator-family
   coverage. A high duplicate rate is fatal for conditioning even if each caption
   reads fine in isolation, because the signal would be clip-invariant.

2. GROUNDEDNESS via SigLIP alignment — the metric the answer-text solve-rate test
   validated on 500 bench clips (retrieval 168x chance, judge 0.746). Encode the
   caption with SigLIP *text* and the clip's FIRST and FINAL frames with the SAME
   SigLIP *image* tower (one shared space => no cross-encoder mismatch, no trained
   probe), then report:
     * dir_delta   = mean[ cos(text, final) - cos(text, first) ]   > 0 means the
                     caption points at the FINAL frame more than the first, i.e. it
                     describes the predicted CHANGE rather than what it was shown.
     * retrieval   = does caption_i retrieve final_i among all sampled finals
                     (top-1/top-5 vs chance)? This is the clip-specificity test that
                     duplicate captions cannot pass.
     * matched vs mismatched cosine gap.
   Sharded (``--shard-index``/``--num-shards``): each shard scores a disjoint slice of
   the sample and writes its own JSON; ``--merge`` combines them into a verdict.

Frames come from the training mp4s (frame 0 and the last decoded frame), so this needs
only the JSONL + the clips already on the PVC.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROBE = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "experiments", "decodability_probe")
if os.path.isdir(_PROBE):
    sys.path.insert(0, _PROBE)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SEED = 0
MIN_CAPTION_CHARS = 15
DIR_DELTA_EPS = 0.005  # the solve-rate 500-clip run measured +0.011 ALL / +0.018 OOD
DUP_FRAC_MAX = 0.10  # >10% of clips sharing a caption => mode collapse
CLOSED_FRAC_MIN = 0.60


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text-dir", required=True, help="dir of shard-*.jsonl from generate_plan_text")
    p.add_argument("--base-path", required=True, help="root the clip video paths are relative to")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample", type=int, default=5000, help="random clips to check (seeded)")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--merge", action="store_true", help="merge existing shard JSONs -> verdict")
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def load_records(text_dir: Path) -> list[dict]:
    """Load every generated record from all shard JSONLs (tolerating partial tails)."""
    recs: list[dict] = []
    for path in sorted(text_dir.glob("shard-*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    recs.append(json.loads(line))
                except Exception:  # noqa: BLE001 - partial trailing line while still writing
                    continue
    return recs


def degeneracy_report(recs: list[dict]) -> dict:
    """Compute label-free degeneracy statistics over ALL loaded records.

    Args:
        recs: Generated records.

    Returns:
        Dict of degeneracy stats plus the flags that gate the verdict.
    """
    n = len(recs)
    caps = [(r.get("caption") or "").strip() for r in recs]
    answers = [(r.get("answer_text") or "").strip() for r in recs]
    closed = [bool(r.get("answer_closed")) for r in recs]
    lens = np.array([len(c) for c in caps], dtype=float)
    tok = np.array([int(r.get("n_gen_tokens") or 0) for r in recs], dtype=float)

    counts: dict[str, int] = {}
    for c in caps:
        counts[c] = counts.get(c, 0) + 1
    dup_clips = sum(v for v in counts.values() if v > 1)
    top_dups = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    fams: dict[str, int] = {}
    for r in recs:
        fam = str(r.get("video", "")).split("/")[0]
        fams[fam] = fams.get(fam, 0) + 1

    return {
        "n_records": n,
        "empty_caption_frac": float(np.mean([c == "" for c in caps])) if n else float("nan"),
        "short_caption_frac": float(np.mean(lens < MIN_CAPTION_CHARS)) if n else float("nan"),
        "empty_answer_frac": float(np.mean([a == "" for a in answers])) if n else float("nan"),
        "answer_closed_frac": float(np.mean(closed)) if n else float("nan"),
        "caption_chars_p10_p50_p90": [float(np.percentile(lens, q)) for q in (10, 50, 90)]
        if n
        else [],
        "gen_tokens_p10_p50_p90": [float(np.percentile(tok, q)) for q in (10, 50, 90)] if n else [],
        "unique_caption_frac": float(len(counts) / n) if n else float("nan"),
        "duplicated_clip_frac": float(dup_clips / n) if n else float("nan"),
        "top_duplicate_captions": [{"count": c, "caption": t[:160]} for t, c in top_dups],
        "n_families": len(fams),
        "family_min_max": [min(fams.values()), max(fams.values())] if fams else [],
    }


def _frames(base_path: Path, video: str):
    """Decode (first, last) frames of a clip as PIL RGB images, or (None, None)."""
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
    except Exception as exc:  # noqa: BLE001 - truncated mp4s exist in VBVR
        logger.warning("decode failed %s: %s", video, exc)
    finally:
        reader.close()
    if first is None or last is None:
        return None, None
    return Image.fromarray(first).convert("RGB"), Image.fromarray(last).convert("RGB")


def _unit(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)


def groundedness(recs: list[dict], base_path: Path, batch_size: int) -> dict:
    """Score caption-vs-(first,final) SigLIP alignment for this shard's records.

    Args:
        recs: This shard's slice of the random sample.
        base_path: Root the clip video paths are relative to.
        batch_size: Encode batch size.

    Returns:
        Per-shard raw arrays + summary needed for the merged verdict.
    """
    import encode_targets  # local: heavy imports stay off module import

    enc = encode_targets.Encoders(device=None)
    t_list, f_list, n_list, kept = [], [], [], []
    for start in range(0, len(recs), batch_size):
        chunk = recs[start : start + batch_size]
        firsts, finals, caps, ids = [], [], [], []
        for r in chunk:
            a, b = _frames(base_path, str(r.get("video", "")))
            if a is None:
                continue
            firsts.append(a)
            finals.append(b)
            caps.append((r.get("caption") or " ").strip() or " ")
            ids.append(str(r.get("video")))
        if not firsts:
            continue
        t_list.append(enc.siglip_text(caps))
        f_list.append(enc.siglip_image(firsts))
        n_list.append(enc.siglip_image(finals))
        kept.extend(ids)
        logger.info(
            "scored %d/%d (kept %d)", min(start + batch_size, len(recs)), len(recs), len(kept)
        )

    if not kept:
        return {"n": 0}
    T, F, N = (np.concatenate(x).astype(np.float32) for x in (t_list, f_list, n_list))
    cos_tf = (_unit(T) * _unit(N)).sum(1)  # caption vs FINAL
    cos_ti = (_unit(T) * _unit(F)).sum(1)  # caption vs FIRST
    return {
        "n": len(kept),
        "clip_ids": kept,
        "cos_text_final": cos_tf.tolist(),
        "cos_text_first": cos_ti.tolist(),
        "text_emb_norm_mean": float(np.linalg.norm(T, axis=1).mean()),
        # embeddings are returned (not JSON-serialised) so the caller can persist them to
        # npz; `merge` needs them to compute POOLED retrieval, which is the clip-specificity
        # test that duplicate captions cannot pass.
        "_emb": (T, N),
    }


def merge(out_dir: Path) -> dict:
    """Merge shard JSONs into a single verdict (retrieval computed on the pooled set)."""
    shards = sorted(out_dir.glob("check-shard-*.json"))
    if not shards:
        raise SystemExit(f"no check-shard-*.json under {out_dir}")
    deg, ids, tf, ti = None, [], [], []
    embs_t, embs_n = [], []
    for p in shards:
        d = json.loads(p.read_text())
        deg = deg or d.get("degeneracy")
        g = d.get("groundedness") or {}
        if g.get("n"):
            ids += g["clip_ids"]
            tf += g["cos_text_final"]
            ti += g["cos_text_first"]
            # embeddings live in the sibling npz (too big for JSON); absent => retrieval skipped
            npz = p.with_suffix(".npz")
            if npz.is_file():
                z = np.load(npz)
                embs_t.append(z["text_emb"].astype(np.float32))
                embs_n.append(z["final_emb"].astype(np.float32))

    tf_a, ti_a = np.asarray(tf, dtype=float), np.asarray(ti, dtype=float)
    n = int(tf_a.size)
    dir_delta = float((tf_a - ti_a).mean()) if n else float("nan")
    frac_pos = float((tf_a > ti_a).mean()) if n else float("nan")
    retr = {}
    if embs_t and embs_n:
        T, N = np.concatenate(embs_t), np.concatenate(embs_n)
        sim = _unit(T) @ _unit(N).T
        order = np.argsort(-sim, axis=1)
        ranks = np.array([int(np.where(order[i] == i)[0][0]) for i in range(sim.shape[0])])
        retr = {
            "top1": float((ranks == 0).mean()),
            "top5": float((ranks < 5).mean()),
            "chance_top1": 1.0 / sim.shape[0],
        }

    # PER-FAMILY dir_delta. Essential for interpretation: some VBVR families are
    # ROUND TRIPS (e.g. G-11 "move off-screen, then return to the center"), so their
    # final frame legitimately EQUALS the first frame. For those, cos(text,final) ==
    # cos(text,first) by construction and dir_delta ~ 0 NO MATTER how good the caption
    # is. Without this breakdown a pile of correct round-trip captions would drag the
    # global mean down and read as a generation failure.
    per_family: dict[str, dict] = {}
    if n and len(ids) == n:
        fam_of = [str(c).split("/")[0] for c in ids]
        for fam in sorted(set(fam_of)):
            sel = np.array([f == fam for f in fam_of], dtype=bool)
            if not sel.any():
                continue
            per_family[fam] = {
                "n": int(sel.sum()),
                "dir_delta": float((tf_a[sel] - ti_a[sel]).mean()),
                "frac_closer_to_final": float((tf_a[sel] > ti_a[sel]).mean()),
            }
    fam_deltas = [v["dir_delta"] for v in per_family.values()]
    fam_summary = {
        "n_families": len(per_family),
        "median_family_dir_delta": float(np.median(fam_deltas)) if fam_deltas else float("nan"),
        "frac_families_positive": float(np.mean([d > 0 for d in fam_deltas]))
        if fam_deltas
        else float("nan"),
        "worst_5": sorted(per_family.items(), key=lambda kv: kv[1]["dir_delta"])[:5],
        "best_5": sorted(per_family.items(), key=lambda kv: -kv[1]["dir_delta"])[:5],
    }

    flags = {
        # median-over-families is robust to round-trip families sitting at ~0
        "dir_delta_ok": bool(dir_delta > DIR_DELTA_EPS)
        or bool(fam_summary["median_family_dir_delta"] > DIR_DELTA_EPS),
        "not_mode_collapsed": bool((deg or {}).get("duplicated_clip_frac", 1.0) <= DUP_FRAC_MAX),
        "answers_closed_ok": bool((deg or {}).get("answer_closed_frac", 0.0) >= CLOSED_FRAC_MIN),
        "captions_nonempty_ok": bool((deg or {}).get("empty_caption_frac", 1.0) < 0.01),
    }
    verdict = "TEXT_LOOKS_GOOD" if all(flags.values()) else "TEXT_SUSPECT"
    return {
        "verdict": verdict,
        "flags": flags,
        "n_scored": n,
        "dir_delta": dir_delta,
        "frac_caption_closer_to_final": frac_pos,
        "cos_text_final_mean": float(tf_a.mean()) if n else float("nan"),
        "cos_text_first_mean": float(ti_a.mean()) if n else float("nan"),
        "retrieval": retr,
        "degeneracy": deg,
        "per_family": per_family,
        "family_summary": fam_summary,
        "thresholds": {
            "dir_delta_eps": DIR_DELTA_EPS,
            "dup_frac_max": DUP_FRAC_MAX,
            "closed_frac_min": CLOSED_FRAC_MIN,
        },
    }


def main() -> None:
    """Score one shard of the random sample, or merge shard results into a verdict."""
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        result = merge(out_dir)
        (out_dir / "check_verdict.json").write_text(json.dumps(result, indent=2))
        print("\n===== PLAN-TEXT CHECK VERDICT =====", flush=True)
        print(f"verdict={result['verdict']}  n_scored={result['n_scored']}", flush=True)
        print(
            f"dir_delta={result['dir_delta']:+.4f} (>{DIR_DELTA_EPS} required)  "
            f"frac_closer_to_final={result['frac_caption_closer_to_final']:.3f}",
            flush=True,
        )
        if result.get("retrieval"):
            r = result["retrieval"]
            print(
                f"retrieval top1={r['top1']:.3f} top5={r['top5']:.3f} "
                f"chance={r['chance_top1']:.5f}",
                flush=True,
            )
        d = result.get("degeneracy") or {}
        print(
            f"closed={d.get('answer_closed_frac')} unique_caps={d.get('unique_caption_frac')} "
            f"dup_clips={d.get('duplicated_clip_frac')} empty={d.get('empty_caption_frac')}",
            flush=True,
        )
        fs = result.get("family_summary") or {}
        if fs:
            print(
                f"families={fs.get('n_families')} median_family_dir_delta="
                f"{fs.get('median_family_dir_delta'):+.4f} "
                f"frac_families_positive={fs.get('frac_families_positive'):.3f}",
                flush=True,
            )
            for label, key in (("WORST", "worst_5"), ("BEST", "best_5")):
                for fam, v in fs.get(key, []):
                    print(
                        f"  {label:5s} {fam[:44]:46s} n={v['n']:4d} "
                        f"dir_delta={v['dir_delta']:+.4f} pos={v['frac_closer_to_final']:.2f}",
                        flush=True,
                    )
        print(f"flags={result['flags']}", flush=True)
        print(f"=== PLAN_TEXT_CHECK_DONE -> {out_dir}/check_verdict.json ===", flush=True)
        return

    recs = load_records(Path(args.text_dir))
    logger.info("loaded %d generated records from %s", len(recs), args.text_dir)
    if not recs:
        raise SystemExit(f"no records under {args.text_dir}")

    deg = degeneracy_report(recs)
    logger.info(
        "degeneracy: %s",
        json.dumps({k: v for k, v in deg.items() if k != "top_duplicate_captions"}),
    )

    rng = random.Random(args.seed)
    sample = recs if len(recs) <= args.sample else rng.sample(recs, args.sample)
    sample.sort(key=lambda r: str(r.get("video")))  # deterministic order across shards
    mine = sample[args.shard_index :: args.num_shards]
    logger.info(
        "sample=%d, shard %d/%d -> %d clips",
        len(sample),
        args.shard_index,
        args.num_shards,
        len(mine),
    )

    g = groundedness(mine, Path(args.base_path), args.batch_size)
    shard_out = out_dir / f"check-shard-{args.shard_index:03d}.json"
    emb = g.pop("_emb", None)
    if emb is not None:
        np.savez_compressed(shard_out.with_suffix(".npz"), text_emb=emb[0], final_emb=emb[1])
    shard_out.write_text(
        json.dumps(
            {
                "degeneracy": deg,
                "groundedness": g,
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "sample_size": len(sample),
            },
            indent=2,
        )
    )
    if g.get("n"):
        tf = np.asarray(g["cos_text_final"])
        ti = np.asarray(g["cos_text_first"])
        logger.info(
            "shard dir_delta=%+.4f (n=%d, frac_closer_to_final=%.3f)",
            float((tf - ti).mean()),
            g["n"],
            float((tf > ti).mean()),
        )
    print(f"=== PLAN_TEXT_CHECK_SHARD_DONE {shard_out} ===", flush=True)


if __name__ == "__main__":
    main()
