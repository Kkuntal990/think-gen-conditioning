#!/usr/bin/env python
"""Add TEXT embeddings of each arm's written answer to the features file.

Three questions need a text representation alongside the hidden states:

1. **Does language reach the target at all?** The oracle's written answer is known-good — it
   lifted VBVR by +0.09. If even that text cannot predict the visual target, the target is
   not language-predictable and Test A's failure is the target's fault, not the VLM's.
2. **Same-modality control.** Do the oracle's hidden states predict the oracle's OWN text
   embedding? If not, the readout cannot decode hidden states at all and no null is
   interpretable.
3. **Does hidden add anything over text?** Blind text is known useless (-0.006 on VBVR). If
   blind->oracle agreement is no larger in hidden space than in text space, the hidden states
   carry nothing the words do not, and hidden-state conditioning has no headroom over text.
   This is the question the whole conditioning thesis rests on.

Also emits SUMMARY-only variants: the answer's last clause is the densest statement of the
final configuration, and averaging it together with step-by-step narration may dilute it.

Usage:
    python add_text_features.py --cache-root ... --features features.npz --out features_v2.npz
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SUMMARY_RE = re.compile(r"SUMMARY\s*:?\s*(.+)\Z", re.IGNORECASE | re.DOTALL)


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--batch", type=int, default=32)
    return p.parse_args()


def summary_of(answer: str) -> str:
    """Extract the SUMMARY clause, falling back to the whole answer.

    Args:
        answer: The model's committed answer text.

    Returns:
        The summary clause if present, else the full answer.
    """
    m = SUMMARY_RE.search(answer or "")
    return (m.group(1).strip() if m else (answer or "").strip()) or "(empty)"


def main() -> None:
    """Embed each arm's answers and write an extended features file."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    args = parse_args()
    d = dict(np.load(args.features, allow_pickle=True))
    videos = [str(v) for v in d["videos"]]
    logger.info("features carry %d clips", len(videos))

    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModel.from_pretrained(args.model).eval()

    def embed(texts: list[str]) -> np.ndarray:
        """Mean-pooled sentence embeddings."""
        out = []
        for s in range(0, len(texts), args.batch):
            enc = tok(
                texts[s : s + args.batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.no_grad():
                h = mdl(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy())
        return np.concatenate(out, 0).astype(np.float32)

    # Read the answer text from the ROLL JSONLs, not the .pt caches. The rolls already store
    # `text` per clip and are a few MB; loading the caches instead streams all 45 GB of hidden
    # states to recover a string, which measured at ~75 min versus ~1 s here.
    for arm, key in (("blind", "blind"), ("oracle_a", "oracle")):
        by_video: dict[str, str] = {}
        rolls = sorted(args.cache_root.glob(f"roll-{arm}-*.jsonl"))
        if not rolls:
            raise SystemExit(f"no roll files for arm {arm} under {args.cache_root}")
        for rp in rolls:
            for line in rp.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    by_video[r["video"]] = r.get("text", "") or ""
        logger.info("%s: %d texts from %d roll files", arm, len(by_video), len(rolls))
        missing = [v for v in videos if v not in by_video]
        if missing:
            raise SystemExit(f"arm {arm} missing text for {len(missing)} clips, e.g. {missing[:3]}")
        full, summ = [], []
        for v in videos:
            txt = by_video[v]
            i = txt.rfind("</think>")
            ans = txt[i + 8 :] if i >= 0 else txt
            full.append(ans.strip() or "(empty)")
            summ.append(summary_of(ans))
        d[f"TEXT_{key}"] = embed(full)
        d[f"TEXTSUM_{key}"] = embed(summ)
        logger.info(
            "%s: text %s  summary %s", arm, d[f"TEXT_{key}"].shape, d[f"TEXTSUM_{key}"].shape
        )
        logger.info("  sample summary: %s", summ[0][:160].replace("\n", " "))

    np.savez(args.out, **d)
    logger.info("=== ADD_TEXT_FEATURES_DONE -> %s ===", args.out)


if __name__ == "__main__":
    main()
