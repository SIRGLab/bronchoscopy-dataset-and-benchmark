"""Run the unified benchmark on the IROS 2023 and JMRR 2024 bronchoscopy datasets.

For every sequence and method the script evaluates
  * all consecutive frame pairs (step = 1 frame): JMRR pair metrics and the
    IROS VO trajectory (ATE / RPE / tracked frames);
  * pairs one second apart (step = 15 frames): JMRR pair metrics.

Raw per-pair results go to --raw (npz); summaries to results/*.json.

    python scripts/run_benchmark.py --iros /data/dataset --lung /data/data --methods orb sift loftr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bronchovo as bv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iros", help="IROS 2023 dataset folder (mp4 + txt)")
    ap.add_argument("--lung", help="JMRR 2024 lung dataset folder (1/, 2/, 3/)")
    ap.add_argument("--methods", nargs="+", default=bv.METHODS)
    ap.add_argument("--steps", nargs="+", type=int, default=[1, 15])
    ap.add_argument("--stride-long", type=int, default=1, help="frame stride for step > 1 pairs")
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=1, help="OpenCV threads per process")
    args = ap.parse_args()
    cv2.setNumThreads(args.threads)
    os.makedirs(args.raw, exist_ok=True)

    seqs = []
    if args.iros:
        seqs += [("iros", n) for n in bv.list_iros_sequences(args.iros)]
    if args.lung:
        seqs += [("lung", n) for n in bv.list_lung_sequences(args.lung)]
    if args.sequences:
        seqs = [s for s in seqs if s[1] in args.sequences or f"lung_{s[1]}" in args.sequences]

    matchers = {m: bv.make_matcher(m) for m in args.methods}
    for ds, name in seqs:
        seq = bv.load_iros_sequence(args.iros, name) if ds == "iros" else bv.load_lung_sequence(args.lung, name)
        frames = None
        for m, M in matchers.items():
            for step in args.steps:
                out = os.path.join(args.raw, f"{seq.name}__{m}__s{step}.npz")
                if os.path.exists(out):
                    continue
                if frames is None:
                    frames = seq.load_frames()
                t0 = time.time()
                r = bv.evaluate_pairs(seq, frames, M, step=step, stride=1 if step == 1 else args.stride_long)
                np.savez_compressed(out, **r)
                ok = (r["status"] == 0).mean() * 100
                print(f"{seq.name:32s} {m:10s} step {step:2d}  estimated {ok:5.1f}%  "
                      f"{float(r['match_fps']):6.1f} pairs/s  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
