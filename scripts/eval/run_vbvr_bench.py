"""Generate VBVR-Bench videos with Wan2.2-TI2V-5B, laid out for VBVR-EvalKit.

For every VBVR-Bench sample (``<gt_base>/{In-Domain_50,Out-of-Domain_50}/<task>/
<idx>/{first_frame.png, prompt.txt}``) this generates an image+text -> video clip
with DiffSynth's TI2V-5B pipeline and writes it to the structure EvalKit expects:

    <out>/<split_folder>/<task>/<idx:05d>.mp4

Then score with VBVR-EvalKit:
    python run_evaluation.py --model_path <out> --gt_base <gt_base>

By default each clip is generated at the bench sample's NATIVE first-frame
resolution and the ground-truth clip's frame count (mirroring the VBVR authors'
``eval_vbvr_bench.py``); this handles the heterogeneous bench (640x480, 1024^2,
...) without anisotropic stretch. Pass --height/--width to force a fixed size
(scale-to-cover + center-crop, never stretched) and --max-pixels to cap native
resolution if a 46 GB A6000 OOMs at 1024^2.

Multi-GPU: launch one process per GPU with --num-shards N --shard i (round-robin
over samples). Use --dit-path to point at a fine-tuned checkpoint (else base).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SPLIT_FOLDERS = ("In-Domain_50", "Out-of-Domain_50")
BASE_MODEL = "Wan-AI/Wan2.2-TI2V-5B"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt-base", type=Path, required=True, help="VBVR-Bench root (the GT).")
    p.add_argument("--out", type=Path, required=True, help="Output root for generated mp4s.")
    p.add_argument(
        "--model-dir",
        type=str,
        default="/outputs/models/Wan2.2-TI2V-5B",
        help="Dir with HF-prefetched TI2V-5B weights (DiT shards, T5, VAE, tokenizer).",
    )
    p.add_argument(
        "--dit-path",
        type=str,
        default="",
        help="Local fine-tuned DiT checkpoint (.safetensors). Empty = base TI2V-5B.",
    )
    p.add_argument(
        "--height",
        type=int,
        default=0,
        help="Fixed gen height (0 = the bench sample's native first-frame height).",
    )
    p.add_argument(
        "--width",
        type=int,
        default=0,
        help="Fixed gen width (0 = native first-frame width).",
    )
    p.add_argument(
        "--num-frames",
        type=int,
        default=0,
        help="Fixed frame count (0 = match the GT clip's frame count, snapped to 4n+1).",
    )
    p.add_argument(
        "--max-pixels",
        type=int,
        default=0,
        help="Cap native gen resolution to this many pixels (0 = uncapped); avoids OOM at 1024^2.",
    )
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--negative-prompt", type=str, default="")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument(
        "--shard", type=int, default=0, help="This process's shard index [0, num_shards)."
    )
    p.add_argument(
        "--limit", type=int, default=0, help="Cap total samples (0 = all); for smoke runs."
    )
    return p.parse_args()


def list_samples(gt_base: Path) -> list[tuple[str, str, str]]:
    """Enumerate VBVR-Bench samples.

    Args:
        gt_base: VBVR-Bench root.

    Returns:
        Sorted list of ``(split_folder, task_name, idx)`` for every sample with a
        ``first_frame.png`` and ``prompt.txt``.
    """
    samples: list[tuple[str, str, str]] = []
    for folder in SPLIT_FOLDERS:
        fpath = gt_base / folder
        if not fpath.is_dir():
            continue
        for task in sorted(p.name for p in fpath.iterdir() if p.is_dir()):
            for sample in sorted(p.name for p in (fpath / task).iterdir() if p.is_dir()):
                sdir = fpath / task / sample
                if (sdir / "first_frame.png").is_file() and (sdir / "prompt.txt").is_file():
                    samples.append((folder, task, sample))
    return samples


def _snap_to_4n1(n: int) -> int:
    """Largest ``m <= n`` with ``m % 4 == 1`` (WAN's 4x VAE temporal-compression rule)."""
    m = max(1, int(n))
    while m > 1 and m % 4 != 1:
        m -= 1
    return m


def gt_num_frames(gt_path: Path) -> int:
    """Frame count of a ground-truth clip, snapped to the nearest valid ``4n+1``.

    Mirrors the VBVR authors' eval (``eval_vbvr_bench.py``), which generates as
    many frames as the ground-truth clip has, rather than a fixed count.
    """
    import imageio

    reader = imageio.get_reader(str(gt_path))
    try:
        n = int(reader.count_frames())
    finally:
        reader.close()
    return _snap_to_4n1(n)


def gen_size(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """Target ``(width, height)`` for generation.

    Preserves the source aspect ratio (no anisotropic stretch), optionally caps
    the total pixels, then snaps each side down to a multiple of 16 (WAN's spatial
    factor).

    Args:
        width: native first-frame width.
        height: native first-frame height.
        max_pixels: cap on ``width * height`` (0 = uncapped).

    Returns:
        ``(target_width, target_height)`` both divisible by 16.
    """
    w, h = float(width), float(height)
    if max_pixels and w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        w, h = w * scale, h * scale
    return max(16, int(w) // 16 * 16), max(16, int(h) // 16 * 16)


def fit_image(image, target_w: int, target_h: int):
    """Resize via scale-to-cover + center-crop (no stretch), like DiffSynth training.

    For the native path the target keeps the source aspect ratio, so this is an
    isotropic resize with only the negligible /16-snap crop; for a fixed
    non-matching aspect it center-crops rather than distorting geometry.
    """
    from PIL import ImageOps

    return ImageOps.fit(image, (target_w, target_h), centering=(0.5, 0.5))


def build_pipeline(model_dir: str, dit_path: str):
    """Build the TI2V-5B pipeline from local PVC weights (base, or fine-tuned DiT).

    Args:
        model_dir: dir with HF-prefetched TI2V-5B files (DiT shards, T5, VAE,
            ``google/umt5-xxl`` tokenizer).
        dit_path: optional fine-tuned DiT checkpoint; overrides the base DiT shards.
    """
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    md = Path(model_dir)
    shards = sorted(str(p) for p in md.glob("diffusion_pytorch_model-*-of-*.safetensors"))
    if not shards:
        shards = [str(md / "diffusion_pytorch_model.safetensors")]
    dit_cfg = (
        ModelConfig(path=dit_path)
        if dit_path
        else ModelConfig(path=shards if len(shards) > 1 else shards[0])
    )
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path=str(md / "models_t5_umt5-xxl-enc-bf16.pth")),
            dit_cfg,
            ModelConfig(path=str(md / "Wan2.2_VAE.pth")),
        ],
        tokenizer_config=ModelConfig(str(md / "google" / "umt5-xxl")),
    )
    return pipe


def main() -> None:
    """Generate VBVR-Bench videos for this shard."""
    import torch
    from diffsynth.utils.data import save_video
    from PIL import Image

    args = parse_args()
    samples = list_samples(args.gt_base)
    if args.limit:
        samples = samples[: args.limit]
    shard = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard]
    logger.info(
        "shard %d/%d: %d of %d samples; dit=%s",
        args.shard,
        args.num_shards,
        len(shard),
        len(samples),
        args.dit_path or "BASE",
    )

    pipe = build_pipeline(args.model_dir, args.dit_path)
    done = 0
    failed = 0
    for folder, task, idx in shard:
        out_mp4 = args.out / folder / task / f"{int(idx):05d}.mp4"
        if out_mp4.exists():
            continue
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        sdir = args.gt_base / folder / task / idx
        try:
            prompt = (sdir / "prompt.txt").read_text().strip()
            ff = Image.open(sdir / "first_frame.png").convert("RGB")
            # Default: generate at the bench sample's NATIVE first-frame resolution +
            # ground-truth frame count (mirrors the VBVR authors' eval). This handles
            # the heterogeneous bench (640x480, 1024^2, ...) without crop/stretch.
            if args.width and args.height:
                target_w, target_h = args.width, args.height
            else:
                target_w, target_h = gen_size(ff.width, ff.height, args.max_pixels)
            num_frames = args.num_frames or gt_num_frames(sdir / "ground_truth.mp4")
            image = fit_image(ff, target_w, target_h)
            video = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                input_image=image,
                height=target_h,
                width=target_w,
                num_frames=num_frames,
                seed=args.seed,
                tiled=True,
            )
            save_video(video, str(out_mp4), fps=args.fps, quality=5)
            done += 1
        except Exception as exc:  # noqa: BLE001 - one bad sample must not kill the shard
            failed += 1
            logger.warning("FAILED %s/%s/%s (%s); skipping", folder, task, idx, exc)
            torch.cuda.empty_cache()
            continue
        if done % 10 == 0:
            logger.info("shard %d: %d/%d generated", args.shard, done, len(shard))
    logger.info("shard %d DONE: %d generated, %d failed -> %s", args.shard, done, failed, args.out)


if __name__ == "__main__":
    main()
