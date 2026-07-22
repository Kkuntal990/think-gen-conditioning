"""Verify DiffSynth's video DataLoader is spawn-worker-safe — CPU-only, no GPU.

Run on the helper pod (which mounts the PVC) BEFORE committing a 4xA100 training
job to ``--dataset_num_workers > 0``. It mirrors ``train.py``'s exact dataset
construction, then checks the two things that break ``multiprocessing_context=
"spawn"`` workers:

1. the ``UnifiedDataset`` instance must be picklable (spawn ships it to workers);
2. spawn workers must actually decode clips with a picklable collate
   (``operator.itemgetter(0)`` — the stock ``collate_fn=lambda x: x[0]`` is NOT
   picklable, which is why the clean-resume patch swaps it).

WHY a file + ``__main__`` guard: spawn workers re-import the entry module, so a
stdin script (no importable ``__main__``) hangs, and unguarded module-level code
re-runs in every worker (recursive spawn). ``train.py`` is guarded the same way,
so this faithfully reproduces the training path. Run it AS A FILE:
``python3 scripts/train/test_spawn_dataloader.py``.

Verified 2026-06-18 on the 100k VBVR set: dataset pickles to ~48 MB (no model),
spawn workers decoded clips at square 384x384 with native frame counts.
"""

import multiprocessing as mp
import operator
import os
import pickle

import torch
from diffsynth.core import UnifiedDataset

BASE = os.environ.get("VBVR_BASE", "/outputs/vbvr")
META = os.environ.get("VBVR_META", "/outputs/vbvr/Wan2.2-TI2V-5B/metadata.csv")
HEIGHT = int(os.environ.get("HEIGHT", "384"))
WIDTH = int(os.environ.get("WIDTH", "384"))
NUM_FRAMES = int(os.environ.get("NUM_FRAMES", "209"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "2"))


def build_dataset() -> UnifiedDataset:
    """Construct the dataset exactly as ``examples/wanvideo/model_training/train.py``."""
    return UnifiedDataset(
        base_path=BASE,
        metadata_path=META,
        repeat=1,
        data_file_keys=["video"],
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=BASE,
            max_pixels=1024 * 1024,
            height=HEIGHT,
            width=WIDTH,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=NUM_FRAMES,
            time_division_factor=4,
            time_division_remainder=1,
        ),
    )


def main() -> None:
    """Run the pickle + spawn-decode checks; raise on failure."""
    ds = build_dataset()
    print("dataset len:", len(ds), flush=True)

    blob = pickle.dumps(ds)
    pickle.loads(blob)
    print(f"[1] PICKLE OK: dataset -> {len(blob)} bytes (spawn-shippable)", flush=True)

    dl = torch.utils.data.DataLoader(
        ds,
        shuffle=True,
        collate_fn=operator.itemgetter(0),
        num_workers=NUM_WORKERS,
        multiprocessing_context=mp.get_context("spawn"),
        # Recreated each epoch so dataset.set_epoch() reaches worker copies exactly as
        # it does in the clean-resume path.
        persistent_workers=False,
        prefetch_factor=2,
        generator=torch.Generator().manual_seed(
            int(os.environ.get("THINKGEN_DATA_SEED", os.environ.get("THINKGEN_SEED", "42")))
        ),
    )
    it = iter(dl)
    for i in range(3):
        b = next(it)
        keys = list(b.keys()) if hasattr(b, "keys") else type(b).__name__
        vid = b.get("video") if hasattr(b, "get") else None
        extra = ""
        if vid is not None:
            extra = f", video_frames={len(vid)}, frame0_size={getattr(vid[0], 'size', None)}"
        print(f"[2] SPAWN batch {i}: keys={keys}{extra}", flush=True)
    print("=== SPAWN DATALOADER WORKS ===", flush=True)


if __name__ == "__main__":
    main()
