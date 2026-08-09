#!/usr/bin/env python
"""Provenance guard for a freshly-extracted decodability-probe-v2 cache root.

THROWAWAY research infra. The probe's mid-late-layer alignment (lever_a PRIMARY
``layer=6`` -> tap layer 31) and its answer-span isolation RIDE on the new caches
carrying the SAME schema as the original ``qwen3vl8b-planning`` bench cache:

    tap_layers == [0, 5, 10, 15, 21, 26, 31, 36]   (8-tap multi_with_final on a 36-layer VLM)
    stage_mask present                              (prefill/postgen bitmask)
    num_answer_tokens present                       (committed-answer span length)

If a re-extraction silently changed the tap policy or dropped a v2 tag, the layer
index would point at the WRONG layer and the answer-span primary would be undefined.
This asserts one sampled cache up-front and FAILS LOUD (non-zero exit) so the k8s Job
stops before spending probe time on a mis-aligned cache.

    python assert_cache_schema.py --cache-root /outputs/vbvr-bench/vlm_cache/qwen3vl8b-endstate
"""

from __future__ import annotations

import argparse
import glob

EXPECTED_TAP_LAYERS = [0, 5, 10, 15, 21, 26, 31, 36]


def main() -> None:
    ap = argparse.ArgumentParser(description="assert a v2 cache root's tap/schema provenance")
    ap.add_argument("--cache-root", required=True, help="the approach's cache root to sample")
    ap.add_argument("--expected-tap-layers", default=",".join(map(str, EXPECTED_TAP_LAYERS)),
                    help="comma-separated tap_layers the bench cache used")
    args = ap.parse_args()

    import torch  # local: keep import-light for laptop compile-checks

    expected = [int(x) for x in args.expected_tap_layers.split(",") if x != ""]
    hits = sorted(glob.glob(f"{args.cache_root}/*/*/*/ground_truth.pt"))
    if not hits:
        raise SystemExit(f"[assert] no ground_truth.pt cached under {args.cache_root}")

    rec = torch.load(hits[0], map_location="cpu", weights_only=False)
    tap_layers = [int(x) for x in rec.get("tap_layers", [])]
    if tap_layers != expected:
        raise SystemExit(
            f"[assert] tap_layers {tap_layers} != expected bench {expected} "
            f"(sampled {hits[0]}); the probe's mid-late layer index would be mis-aligned."
        )
    if rec.get("stage_mask") is None:
        raise SystemExit(f"[assert] stage_mask missing in {hits[0]} (need a v2 cache)")
    if rec.get("num_answer_tokens") is None:
        raise SystemExit(f"[assert] num_answer_tokens missing in {hits[0]} (need a v2 cache)")

    print(
        f"[assert] OK ({len(hits)} caches under {args.cache_root}) "
        f"tap_layers={tap_layers} num_answer_tokens={int(rec['num_answer_tokens'])} "
        f"stage_mask=present",
        flush=True,
    )


if __name__ == "__main__":
    main()
