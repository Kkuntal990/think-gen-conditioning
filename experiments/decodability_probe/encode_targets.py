"""Encode the GT / baseline-input targets for the decodability probe.

THROWAWAY research probe — self-contained, imports NOTHING from ``src/`` or
``scripts/`` (only its sibling ``data_io.py``). Runs on the GPU/extraction pod
where the ``vlm`` extra (torch/transformers/imageio/pillow) is installed.

Encoders (all frozen):
  * DINOv2 (facebook/dinov2-large)        -> image CLS (global) + patch-grid tokens
  * SigLIP (google/siglip-base-patch16-224) -> image embedding AND text embedding

Targets Y (the GT structure to be decoded):
  * final frame      -> the LAST decoded frame of ground_truth.mp4 (there is NO
                        final_frame.png in the GT tree) -> DINOv2 CLS, DINOv2
                        patch grid, SigLIP image
  * trajectory       -> K=8 uniformly-sampled ground_truth.mp4 frames, each DINOv2
                        CLS -> a [K, d] sequence (carries the signal for
                        return-to-origin families where the final frame ~= first)
Baseline inputs (the info the generator already has):
  * first_frame.png  -> DINOv2 CLS, DINOv2 patch grid, SigLIP image
  * prompt.txt       -> SigLIP text embedding

Robustness: every clip's decode/encode is wrapped in try/except — one unreadable
PNG or corrupt/zero-frame mp4 warns + skips that clip (its row is dropped from
ALL arrays so ordering stays aligned), never aborting the whole job.

Writes to ``<out_dir>/`` (default /outputs/analysis/decodability_probe/):
  * targets.npz         : clip_ids, final_dino_cls, final_dino_patch(fp16),
                          final_siglip, traj_dino_cls
  * baseline_inputs.npz : clip_ids, first_dino_cls, first_dino_patch(fp16),
                          first_siglip, prompt_siglip

Clip ordering / ids are the canonical ``"<split>/<task>/<idx>"`` from data_io, so
every array row aligns with the reasoning features the probe module builds.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import data_io
import numpy as np
from data_io import Clip

if TYPE_CHECKING:  # heavy import only for type checkers, never at runtime
    from PIL.Image import Image as PILImage

# --------------------------------------------------------------------------- #
# Model ids + config
# --------------------------------------------------------------------------- #
DINOV2_ID = "facebook/dinov2-large"
SIGLIP_ID = "google/siglip-base-patch16-224"
K_TRAJ = 8  # uniformly-sampled trajectory frames per clip


# --------------------------------------------------------------------------- #
# Encoder bundle (lazy heavy imports; models loaded once)
# --------------------------------------------------------------------------- #
class Encoders:
    """Frozen DINOv2 + SigLIP, loaded once and reused for every clip."""

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # DINOv2-large: last_hidden_state[:,0]=CLS, [:,1:]=patch grid (patch14 @224
        # -> 16x16=256 patches, d=1024). No register tokens in this checkpoint.
        self.dino_proc = AutoImageProcessor.from_pretrained(DINOV2_ID)
        self.dino = AutoModel.from_pretrained(DINOV2_ID).to(device).eval()

        # SigLIP-base: get_image_features / get_text_features -> pooled d=768.
        self.siglip_proc = AutoProcessor.from_pretrained(SIGLIP_ID)
        self.siglip = AutoModel.from_pretrained(SIGLIP_ID).to(device).eval()

        for p in list(self.dino.parameters()) + list(self.siglip.parameters()):
            p.requires_grad_(False)

    # ---- image encoders --------------------------------------------------- #
    def dino_encode(self, images: Sequence["PILImage"]) -> tuple[np.ndarray, np.ndarray]:
        """DINOv2 -> (cls [B, d] float32, patch [B, P, d] float32)."""
        torch = self.torch
        inp = self.dino_proc(images=list(images), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.dino(**inp)
        hs = out.last_hidden_state  # [B, 1+P, d]
        cls = hs[:, 0, :].float().cpu().numpy()
        patch = hs[:, 1:, :].float().cpu().numpy()
        return cls, patch

    def dino_cls(self, images: Sequence["PILImage"]) -> np.ndarray:
        return self.dino_encode(images)[0]

    def siglip_image(self, images: Sequence["PILImage"]) -> np.ndarray:
        """SigLIP image embedding -> [B, d] float32."""
        torch = self.torch
        inp = self.siglip_proc(images=list(images), return_tensors="pt").to(self.device)
        with torch.no_grad():
            feat = self.siglip.get_image_features(**inp)
        return feat.float().cpu().numpy()

    def siglip_text(self, texts: Sequence[str]) -> np.ndarray:
        """SigLIP text embedding -> [B, d] float32. Empty strings -> a single space."""
        torch = self.torch
        texts = [t if t.strip() else " " for t in texts]
        # SigLIP requires fixed-length ("max_length") padding for text.
        inp = self.siglip_proc(
            text=list(texts),
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            feat = self.siglip.get_text_features(**inp)
        return feat.float().cpu().numpy()


# --------------------------------------------------------------------------- #
# Image / video IO (pillow + imageio)
# --------------------------------------------------------------------------- #
def _load_image(path: Path) -> "PILImage":
    from PIL import Image

    return Image.open(path).convert("RGB")


def _read_k_frames(path: Path, k: int = K_TRAJ) -> list["PILImage"]:
    """Uniformly sample ``k`` RGB frames from a video as PIL images.

    The last returned frame (index k-1) is the video's LAST frame — encode_all
    reuses it as the "final frame" target, so no separate PNG is needed.

    Memory-safe: prefers random-access ``get_data`` at sampled indices using the
    reported frame count; if that fails (e.g. ffmpeg over-reports ``nframes``,
    which is common when it is estimated from duration*fps) it opens a FRESH
    reader and streams every frame from position 0 (a stale, already-advanced
    reader could otherwise silently sample only the tail). Raises RuntimeError if
    no frames decode at all.
    """
    import imageio.v2 as imageio
    from PIL import Image

    # ---- fast path: random access on a first reader ----------------------- #
    reader = imageio.get_reader(str(path), "ffmpeg")
    try:
        meta = reader.get_meta_data()
        nframes = meta.get("nframes", None)
        finite = isinstance(nframes, int) and 0 < nframes < 10**7
        if finite:
            idxs = np.linspace(0, nframes - 1, num=k).round().astype(int)
            frames: list[Image.Image] = []
            ok = True
            for i in idxs:
                try:
                    frames.append(Image.fromarray(reader.get_data(int(i))).convert("RGB"))
                except (IndexError, RuntimeError):
                    ok = False  # over-reported count -> abandon random access
                    break
            if ok and len(frames) == k:
                return frames
    finally:
        reader.close()

    # ---- fallback: a FRESH reader, stream all frames from frame 0 --------- #
    reader2 = imageio.get_reader(str(path), "ffmpeg")
    try:
        all_frames = [Image.fromarray(fr).convert("RGB") for fr in reader2]
    finally:
        reader2.close()
    if not all_frames:
        raise RuntimeError(f"no frames decoded from {path}")
    idxs = np.linspace(0, len(all_frames) - 1, num=k).round().astype(int)
    return [all_frames[i] for i in idxs]


# --------------------------------------------------------------------------- #
# Batched encoding driver
# --------------------------------------------------------------------------- #
def _batched(seq: Sequence, n: int):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def encode_all(
    clips: Sequence[Clip],
    out_dir: str | Path = data_io.DEFAULT_OUT_DIR,
    device: str | None = None,
    batch_size: int = 16,
) -> None:
    """Encode every clip's targets + baseline inputs and cache them to ``out_dir``.

    Produces ``targets.npz`` and ``baseline_inputs.npz`` with rows aligned to the
    canonical clip ordering of ``clips`` (use ``data_io.list_clips`` to obtain it).
    Patch grids are stored fp16 to keep the archives modest; pooled vectors fp32.

    The "final frame" target is the LAST decoded frame of ground_truth.mp4 (no
    final_frame.png exists). Any clip that fails to decode/encode is warned about
    and SKIPPED (its row is dropped from every array so ordering stays aligned).
    """
    if len(clips) == 0:
        raise SystemExit(
            "[encode_targets] no clips discovered; check --gt-base / --cache-root / --require-cache"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = Encoders(device=device)

    clip_ids: list[str] = []
    final_cls, final_patch, final_sig = [], [], []
    first_cls, first_patch, first_sig = [], [], []
    prompt_sig, traj_cls = [], []
    skipped: list[str] = []

    n = len(clips)
    for bstart in range(0, n, batch_size):
        batch = list(clips[bstart : bstart + batch_size])

        # --- per-clip decode with skip-on-failure (keeps arrays row-aligned) --- #
        valid: list[Clip] = []
        first_imgs: list["PILImage"] = []
        final_imgs: list["PILImage"] = []
        traj_frames: list[list["PILImage"]] = []
        prompts: list[str] = []
        for c in batch:
            try:
                fi = _load_image(c.first_frame)
                frames = _read_k_frames(c.video, K_TRAJ)  # last frame == final frame
                if not frames:
                    raise RuntimeError("no frames decoded")
            except Exception as exc:  # noqa: BLE001 - throwaway probe, best-effort
                warnings.warn(f"[encode_targets] skipping {c.clip_id}: {exc}")
                skipped.append(c.clip_id)
                continue
            valid.append(c)
            first_imgs.append(fi)
            final_imgs.append(frames[-1])  # final = last decoded mp4 frame
            traj_frames.append(frames)
            prompts.append(c.read_prompt())

        if not valid:
            print(f"[encode_targets] {min(bstart + batch_size, n)}/{n} (whole batch skipped)", flush=True)
            continue

        # --- image + text embeddings (batched over the valid clips) --- #
        fc, fp = enc.dino_encode(final_imgs)
        ic, ip = enc.dino_encode(first_imgs)
        fs = enc.siglip_image(final_imgs)
        is_ = enc.siglip_image(first_imgs)
        ps = enc.siglip_text(prompts)

        final_cls.append(fc)
        final_patch.append(fp.astype(np.float16))
        final_sig.append(fs)
        first_cls.append(ic)
        first_patch.append(ip.astype(np.float16))
        first_sig.append(is_)
        prompt_sig.append(ps)

        # --- trajectory: per-clip (K frames each -> DINOv2 CLS) --- #
        for c, frames in zip(valid, traj_frames):
            tcls = enc.dino_cls(frames)  # [K, d]
            if tcls.shape[0] != K_TRAJ:  # guard short decodes
                pad = np.repeat(tcls[-1:], K_TRAJ - tcls.shape[0], axis=0)
                tcls = np.concatenate([tcls, pad], axis=0)
            traj_cls.append(tcls[None, ...])  # [1, K, d]
            clip_ids.append(c.clip_id)

        print(f"[encode_targets] {min(bstart + batch_size, n)}/{n} clips seen "
              f"({len(clip_ids)} encoded, {len(skipped)} skipped)", flush=True)

    if not clip_ids:
        raise SystemExit(
            f"[encode_targets] every one of {n} clips failed to decode/encode "
            f"(skipped={len(skipped)}); nothing to write"
        )

    # plain string dtype (NOT object) so np.load reads clip_ids without allow_pickle
    ids_arr = np.array(clip_ids)
    targets = {
        "clip_ids": ids_arr,
        "final_dino_cls": np.concatenate(final_cls).astype(np.float32),
        "final_dino_patch": np.concatenate(final_patch).astype(np.float16),
        "final_siglip": np.concatenate(final_sig).astype(np.float32),
        "traj_dino_cls": np.concatenate(traj_cls).astype(np.float32),
    }
    baselines = {
        "clip_ids": ids_arr,
        "first_dino_cls": np.concatenate(first_cls).astype(np.float32),
        "first_dino_patch": np.concatenate(first_patch).astype(np.float16),
        "first_siglip": np.concatenate(first_sig).astype(np.float32),
        "prompt_siglip": np.concatenate(prompt_sig).astype(np.float32),
    }

    np.savez_compressed(out_dir / "targets.npz", **targets)
    np.savez_compressed(out_dir / "baseline_inputs.npz", **baselines)

    manifest = {
        "n_clips": len(clip_ids),
        "n_skipped": len(skipped),
        "skipped_clip_ids": skipped,
        "dinov2_id": DINOV2_ID,
        "siglip_id": SIGLIP_ID,
        "k_traj": K_TRAJ,
        "shapes": {
            k: list(v.shape) for k, v in {**targets, **baselines}.items() if k != "clip_ids"
        },
    }
    (out_dir / "encode_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[encode_targets] wrote targets.npz + baseline_inputs.npz to {out_dir}", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main() -> None:
    ap = argparse.ArgumentParser(
        description="Encode GT/baseline targets for the decodability probe"
    )
    ap.add_argument("--gt-base", default=data_io.DEFAULT_GT_BASE)
    ap.add_argument("--cache-root", default=data_io.DEFAULT_CACHE_ROOT)
    ap.add_argument("--out-dir", default=data_io.DEFAULT_OUT_DIR)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="encode only the first N clips (0=all)")
    ap.add_argument(
        "--require-cache",
        action="store_true",
        default=True,
        help="only encode clips that also have a reasoning cache (default)",
    )
    ap.add_argument("--no-require-cache", dest="require_cache", action="store_false")
    args = ap.parse_args()

    clips = data_io.list_clips(args.gt_base, args.cache_root, require_cache=args.require_cache)
    if args.limit:
        clips = clips[: args.limit]
    print(f"[encode_targets] {len(clips)} clips to encode", flush=True)
    encode_all(clips, out_dir=args.out_dir, device=args.device, batch_size=args.batch_size)


if __name__ == "__main__":
    _main()
