#!/usr/bin/env python
"""Encode the probe's target Y and nuisance features B with an INDEPENDENT vision encoder.

Why DINOv2 and not Qwen's own vision tower. The probe reads Qwen hidden states; asking them
to predict *Qwen's* view of a frame lets a match arise from identity rather than content —
and on the oracle arm that is an exact leak, because ``hidden_states[0]`` is ``inputs_embeds``
and the oracle was shown the true final frame. A different encoder has different geometry,
so any match has to be earned.

Outputs, per clip:

* ``Y = f(final) - f(first)`` — the DELTA, not the final frame. The previous probe died
  because its target was ~fully predicted by the first frame (baseline cosine 0.936); a
  delta removes the static component that made the task trivial.
* ``B`` — first-frame embedding (PCA) + prompt embedding (PCA) + scalars. Everything the
  probe must NOT be rewarded for knowing.
* ``PERFECT`` — an embedding of the true final frame, used ONLY by the PF-0 ceiling gate as
  a known-perfect source. It never enters Tests A/B/C.

Usage:
    python encode_targets.py --metadata-csv ... --base-path ... --out targets.npz
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CSV_VIDEO, CSV_PROMPT = "video", "prompt"


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata-csv", type=Path, required=True)
    p.add_argument("--base-path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="facebook/dinov2-large")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def read_rows(csv_path: Path, limit: int = 0) -> list[dict[str, str]]:
    """Read the bench metadata CSV with a real CSV reader (prompts contain newlines).

    Args:
        csv_path: ``video,prompt`` CSV.
        limit: Optional row cap.

    Returns:
        Row dicts.
    """
    csv.field_size_limit(10**9)
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows[:limit] if limit else rows


def family_of(video_rel: str) -> str:
    """Generator/task family for a bench clip path."""
    parts = [p for p in Path(video_rel).parts if p]
    return parts[-3] if len(parts) >= 3 else (parts[0] if parts else "")


def pca_fit_transform(x: np.ndarray, k: int) -> np.ndarray:
    """Center and project onto the top-``k`` principal components.

    Fit on all rows deliberately: B is a *nuisance* block, and the probe is only ever
    rewarded for predicting Y beyond B. Making B slightly too expressive is the
    conservative direction — it can only remove signal, never manufacture it.

    Args:
        x: ``[n, d]`` embeddings.
        k: Component count.

    Returns:
        ``[n, min(k, d, n)]`` scores.
    """
    xc = x - x.mean(0, keepdims=True)
    k = min(k, min(xc.shape))
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:k].T


def main() -> None:
    """Encode first/final frames and prompts, and write the targets npz."""
    import sys

    import torch
    from transformers import AutoImageProcessor, AutoModel

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data"))
    from generate_plan_text import load_frames  # noqa: PLC0415

    from think_gen import planprobe as C

    args = parse_args()
    rows = read_rows(args.metadata_csv, args.limit)
    logger.info("encoding %d clips with %s", len(rows), args.model)

    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float32).cuda().eval()

    firsts, finals, keep = [], [], []
    for i, row in enumerate(rows):
        try:
            imgs = load_frames(args.base_path, row[CSV_VIDEO], 0, 2)
        except Exception as exc:  # noqa: BLE001 — one bad clip must not kill the pass
            logger.warning("skip %s: %s", row[CSV_VIDEO], exc)
            continue
        if len(imgs) < 2:
            logger.warning("skip %s: needs first AND final frame", row[CSV_VIDEO])
            continue
        firsts.append(imgs[0])
        finals.append(imgs[-1])
        keep.append(row)
        if (i + 1) % 100 == 0:
            logger.info("  decoded %d/%d", i + 1, len(rows))

    def embed(images: list) -> np.ndarray:
        """CLS embedding for a list of PIL images."""
        out = []
        for s in range(0, len(images), args.batch):
            batch = images[s : s + args.batch]
            enc = proc(images=batch, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = model(**enc).last_hidden_state[:, 0, :]
            out.append(h.float().cpu().numpy())
        return np.concatenate(out, 0)

    e_first, e_final = embed(firsts), embed(finals)
    logger.info("embeddings: first %s final %s", e_first.shape, e_final.shape)

    # THE TARGET: the delta. A saturation check is printed here and gated in PF-1 — if the
    # first frame already predicts the target, the whole probe is uninterpretable.
    y = e_final - e_first
    cos = (e_first * e_final).sum(1) / (
        np.linalg.norm(e_first, axis=1) * np.linalg.norm(e_final, axis=1) + 1e-12
    )
    logger.info("SATURATION CHECK: mean cos(first, final) = %.4f", float(cos.mean()))
    logger.info("  (the retired probe's target sat at 0.936; the DELTA target removes this)")

    prompts = [r[CSV_PROMPT] for r in keep]
    # Cheap, deterministic prompt features: character n-gram hashing. A text encoder would
    # be better but adds a second model; B only has to absorb prompt-driven variance.
    rng = np.random.default_rng(0)
    proj = rng.standard_normal((4096, 64)).astype(np.float32) / 8.0
    pv = np.zeros((len(prompts), 4096), dtype=np.float32)
    for i, t in enumerate(prompts):
        for j in range(len(t) - 2):
            pv[i, hash(t[j : j + 3]) % 4096] += 1.0
    e_prompt = pv @ proj

    b_dim, p_dim, _ = C.B_DIMS
    b = np.hstack(
        [
            pca_fit_transform(e_first, b_dim),
            pca_fit_transform(e_prompt, p_dim),
            np.array([[len(t)] for t in prompts], dtype=np.float32),
        ]
    ).astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        videos=np.array([r[CSV_VIDEO] for r in keep]),
        families=np.array([family_of(r[CSV_VIDEO]) for r in keep]),
        Y=y.astype(np.float32),
        B=b,
        PERFECT=e_final.astype(np.float32),
        E_FIRST=e_first.astype(np.float32),
        saturation_cos=float(cos.mean()),
    )
    logger.info("=== ENCODE_TARGETS_DONE n=%d -> %s ===", len(keep), args.out)


if __name__ == "__main__":
    main()
