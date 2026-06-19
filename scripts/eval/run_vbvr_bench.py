"""Generate VBVR-Bench videos with Wan2.2-TI2V-5B, laid out for VBVR-EvalKit.

This **mirrors the VBVR authors' official eval** (``Video-Reason/VBVR-Wan2.2``
``examples/wanvideo/model_training/validate_lora/eval_vbvr_bench.py``) so the
``mean_score`` is leaderboard-comparable. For every VBVR-Bench sample
(``<gt_base>/{In-Domain_50,Out-of-Domain_50}/<task>/<idx>/{first_frame.png,
prompt.txt, ground_truth.mp4}``) it generates an image+text -> video clip and
writes it to the structure EvalKit expects:

    <out>/<split_folder>/<task>/<idx:05d>.mp4

Then score with VBVR-EvalKit:
    python run_evaluation.py --model_path <out> --gt_base <gt_base>

**Exact-replication settings (match the authors verbatim):**
- **resolution** = the first frame's **raw** ``height``/``width`` (no /16 snap, no
  cap) — the bench frames are already model-aligned;
- **num_frames** = the GT clip's **raw** frame count via ffprobe (no 4n+1 snap);
- **negative_prompt** = the standard Wan negative prompt (NOT empty);
- **seed = 1**, ``tiled=True``, **fps = 16**, ``save_video(..., quality=5)``.

Deviation knobs (default OFF; only for our infra, change the number if used):
- ``--max-pixels N`` caps native resolution (downscale + /16 re-align) if a 46 GB
  A6000 OOMs at 1024² — a documented deviation from the authors; prefer ``--offload``
  or an A100 to stay exact.
- ``--offload`` enables DiffSynth model CPU-offload (mirrors the authors' vram_config)
  so native-res generation fits on a smaller GPU.
- ``--height/--width`` force a fixed size (cover+center-crop) — also a deviation.

Multi-GPU: launch one process per GPU with ``--num-shards N --shard i``. Use
``--dit-path`` to point at a fine-tuned checkpoint (else base TI2V-5B).
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SPLIT_FOLDERS = ("In-Domain_50", "Out-of-Domain_50")
BASE_MODEL = "Wan-AI/Wan2.2-TI2V-5B"

# The standard Wan negative prompt, verbatim from the VBVR authors' eval script
# (Video-Reason/VBVR-Wan2.2 eval_vbvr_bench.py). MUST match for a comparable score.
NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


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
        "--lora-path",
        type=str,
        default="",
        help="Local LoRA adapter (.safetensors) to fuse onto the BASE DiT via "
        "pipe.load_lora. Mutually exclusive with --dit-path (full-FT replacement).",
    )
    p.add_argument(
        "--lora-alpha",
        type=float,
        default=1.0,
        help="Inference-time LoRA merge strength for --lora-path (1.0 = full; the "
        "authors' eval default). NOT the training-time alpha.",
    )
    p.add_argument(
        "--height",
        type=int,
        default=0,
        help="DEVIATION: force gen height (0 = the bench sample's raw first-frame height).",
    )
    p.add_argument(
        "--width",
        type=int,
        default=0,
        help="DEVIATION: force gen width (0 = raw first-frame width).",
    )
    p.add_argument(
        "--num-frames",
        type=int,
        default=0,
        help="DEVIATION: force frame count (0 = the GT clip's raw frame count, like the authors).",
    )
    p.add_argument(
        "--max-pixels",
        type=int,
        default=0,
        help="DEVIATION (default off): cap native gen resolution to N pixels to avoid OOM; "
        "prefer --offload or an A100 to stay exact.",
    )
    p.add_argument(
        "--offload",
        action="store_true",
        help="Enable DiffSynth model CPU-offload (mirrors the authors' vram_config) so "
        "native-res generation fits on a 46 GB GPU.",
    )
    p.add_argument("--fps", type=int, default=16, help="Output fps (authors: 16).")
    p.add_argument("--seed", type=int, default=1, help="Generation seed (authors: 1).")
    p.add_argument(
        "--negative-prompt",
        type=str,
        default=NEGATIVE_PROMPT,
        help="Negative prompt (default = the authors' standard Wan negative prompt).",
    )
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


def gt_num_frames(gt_path: Path) -> int:
    """Raw frame count of a ground-truth clip, via ffprobe (matches the authors).

    The authors' ``eval_vbvr_bench.py`` counts frames with
    ``ffprobe -count_packets -show_entries stream=nb_read_packets`` and passes the
    **raw** count to the pipeline (no 4n+1 snapping). We do the same, with an
    imageio fallback if ffprobe is unavailable.
    """
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "csv=p=0",
        str(gt_path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        return int(out)
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
        import imageio

        reader = imageio.get_reader(str(gt_path))
        try:
            return int(reader.count_frames())
        finally:
            reader.close()


def capped_size(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """DEVIATION path: aspect-preserving downscale to <= max_pixels, /16-aligned.

    Only used when ``--max-pixels`` is set (OOM escape hatch). The exact path keeps
    the raw first-frame size instead.
    """
    w, h = float(width), float(height)
    if max_pixels and w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        w, h = w * scale, h * scale
    return max(16, int(w) // 16 * 16), max(16, int(h) // 16 * 16)


def build_pipeline(
    model_dir: str,
    dit_path: str,
    offload: bool = False,
    lora_path: str = "",
    lora_alpha: float = 1.0,
):
    """Build the TI2V-5B pipeline from local PVC weights (base, full-FT DiT, or +LoRA).

    Args:
        model_dir: dir with HF-prefetched TI2V-5B files (DiT shards, T5, VAE,
            ``google/umt5-xxl`` tokenizer).
        dit_path: optional fine-tuned DiT checkpoint; overrides the base DiT shards.
        offload: enable CPU offload (mirrors the authors' vram_config) for native-res
            generation on a smaller GPU.
        lora_path: optional LoRA adapter (.safetensors) fused onto the BASE DiT via
            ``pipe.load_lora`` at strength ``lora_alpha``. Mutually exclusive with
            ``dit_path`` (the base DiT must stay for the adapter to fuse onto).
        lora_alpha: inference-time LoRA merge strength (1.0 = full).
    """
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    md = Path(model_dir)
    shards = sorted(str(p) for p in md.glob("diffusion_pytorch_model-*-of-*.safetensors"))
    if not shards:
        shards = [str(md / "diffusion_pytorch_model.safetensors")]
    cfg_kwargs: dict = {}
    if offload:
        # Mirror the authors' vram_config: keep weights on CPU, compute on GPU.
        cfg_kwargs = {
            "offload_dtype": torch.bfloat16,
            "offload_device": "cpu",
            "onload_dtype": torch.bfloat16,
            "onload_device": "cuda",
            "computation_dtype": torch.bfloat16,
            "computation_device": "cuda",
        }
    dit_cfg = (
        ModelConfig(path=dit_path, **cfg_kwargs)
        if dit_path
        else ModelConfig(path=shards if len(shards) > 1 else shards[0], **cfg_kwargs)
    )
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path=str(md / "models_t5_umt5-xxl-enc-bf16.pth"), **cfg_kwargs),
            dit_cfg,
            ModelConfig(path=str(md / "Wan2.2_VAE.pth"), **cfg_kwargs),
        ],
        tokenizer_config=ModelConfig(str(md / "google" / "umt5-xxl")),
    )
    if lora_path:
        # LoRA: keep the BASE DiT, fuse the trained adapter on top. The dense
        # TI2V-5B has a single ``pipe.dit`` (unlike the A14B's dit/dit2 experts).
        pipe.load_lora(pipe.dit, lora_path, alpha=lora_alpha)
    return pipe


def main() -> None:
    """Generate VBVR-Bench videos for this shard, mirroring the authors' settings."""
    import torch
    from diffsynth.utils.data import save_video
    from PIL import Image

    args = parse_args()
    if args.dit_path and args.lora_path:
        raise SystemExit(
            "--dit-path (full-FT replacement) and --lora-path (adapter on base) are "
            "mutually exclusive; pass exactly one (or neither for the base model)."
        )
    samples = list_samples(args.gt_base)
    if args.limit:
        samples = samples[: args.limit]
    shard = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard]
    logger.info(
        "shard %d/%d: %d of %d samples; model=%s; seed=%d; offload=%s",
        args.shard,
        args.num_shards,
        len(shard),
        len(samples),
        f"LORA({args.lora_path}@{args.lora_alpha})"
        if args.lora_path
        else (args.dit_path or "BASE"),
        args.seed,
        args.offload,
    )

    pipe = build_pipeline(
        args.model_dir,
        args.dit_path,
        offload=args.offload,
        lora_path=args.lora_path,
        lora_alpha=args.lora_alpha,
    )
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
            # EXACT: pass the raw first frame and its raw H/W (like the authors), and
            # the GT clip's raw frame count. The bench frames are already model-aligned.
            input_image = Image.open(sdir / "first_frame.png").convert("RGB")
            if args.width and args.height:  # deviation: forced fixed size
                from PIL import ImageOps

                target_w, target_h = args.width, args.height
                input_image = ImageOps.fit(input_image, (target_w, target_h), centering=(0.5, 0.5))
            elif args.max_pixels:  # deviation: OOM escape hatch
                target_w, target_h = capped_size(
                    input_image.width, input_image.height, args.max_pixels
                )
                from PIL import ImageOps

                input_image = ImageOps.fit(input_image, (target_w, target_h), centering=(0.5, 0.5))
            else:  # EXACT authors' path: raw native size
                target_w, target_h = input_image.width, input_image.height
            num_frames = args.num_frames or gt_num_frames(sdir / "ground_truth.mp4")
            video = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                input_image=input_image,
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
