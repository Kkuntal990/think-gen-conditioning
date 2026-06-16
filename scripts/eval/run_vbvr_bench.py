"""Generate VBVR-Bench videos with Wan2.2-TI2V-5B, laid out for VBVR-EvalKit.

For every VBVR-Bench sample (``<gt_base>/{In-Domain_50,Out-of-Domain_50}/<task>/
<idx>/{first_frame.png, prompt.txt}``) this generates an image+text -> video clip
with DiffSynth's TI2V-5B pipeline and writes it to the structure EvalKit expects:

    <out>/<split_folder>/<task>/<idx:05d>.mp4

Then score with VBVR-EvalKit:
    python run_evaluation.py --model_path <out> --gt_base <gt_base>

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
        "--dit-path",
        type=str,
        default="",
        help="Local fine-tuned DiT checkpoint (.safetensors). Empty = base TI2V-5B.",
    )
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num-frames", type=int, default=49)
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


def build_pipeline(dit_path: str):
    """Build the TI2V-5B pipeline (base, or with a fine-tuned DiT)."""
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    dit_cfg = (
        ModelConfig(path=dit_path)
        if dit_path
        else ModelConfig(
            model_id=BASE_MODEL, origin_file_pattern="diffusion_pytorch_model*.safetensors"
        )
    )
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(model_id=BASE_MODEL, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
            dit_cfg,
            ModelConfig(model_id=BASE_MODEL, origin_file_pattern="Wan2.2_VAE.pth"),
        ],
        tokenizer_config=ModelConfig(
            model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"
        ),
    )
    return pipe


def main() -> None:
    """Generate VBVR-Bench videos for this shard."""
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

    pipe = build_pipeline(args.dit_path)
    done = 0
    for folder, task, idx in shard:
        out_mp4 = args.out / folder / task / f"{int(idx):05d}.mp4"
        if out_mp4.exists():
            continue
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        sdir = args.gt_base / folder / task / idx
        prompt = (sdir / "prompt.txt").read_text().strip()
        image = (
            Image.open(sdir / "first_frame.png").convert("RGB").resize((args.width, args.height))
        )
        video = pipe(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            input_image=image,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            seed=args.seed,
            tiled=True,
        )
        save_video(video, str(out_mp4), fps=args.fps, quality=5)
        done += 1
        if done % 10 == 0:
            logger.info("shard %d: %d/%d generated", args.shard, done, len(shard))
    logger.info("shard %d DONE: %d generated -> %s", args.shard, done, args.out)


if __name__ == "__main__":
    main()
