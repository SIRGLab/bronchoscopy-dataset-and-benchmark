"""Hero banner and example-match figure.

    python scripts/make_hero.py --iros /data/dataset --lung /data/data --raw results/raw
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bronchovo as bv  # noqa: E402
from bronchovo.pose import undistort  # noqa: E402

plt.rcParams.update({"font.size": 13, "font.weight": "bold", "axes.titleweight": "bold",
                     "savefig.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white"})

PALETTE = {"orb": "#257de0", "sift": "#f47230", "akaze": "#00b894", "brisk": "#f2a600",
           "freak": "#ee7fac", "shitomasi": "#008a17", "superglue": "#6a4ce2", "loftr": "#ec4647"}


def nth_frame(seq, k, gray=False):
    for i, f in enumerate(seq.frames(gray=gray)):
        if i == k:
            return f


def inlier_matches(seq, m, a, b):
    pm = m.match_pairs([a], [b])[0]
    if len(pm.pts0) < 8:
        return pm.pts0, pm.pts1
    p0 = undistort(pm.pts0, seq.K, seq.dist)
    p1 = undistort(pm.pts1, seq.K, seq.dist)
    E, mask = cv2.findEssentialMat(p0, p1, seq.K, method=cv2.RANSAC, prob=0.9999, threshold=0.5)
    if mask is None:
        return pm.pts0[:0], pm.pts1[:0]
    k = mask.ravel().astype(bool)
    return pm.pts0[k], pm.pts1[k]


def flow_panel(ax, img, p0, p1, color, title, n=160):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if len(p0) > n:
        sel = np.random.default_rng(0).choice(len(p0), n, replace=False)
        p0, p1 = p0[sel], p1[sel]
    for a, b in zip(p0, p1):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=9))
    ax.scatter(p0[:, 0], p0[:, 1], s=9, color="white", edgecolors=color, linewidths=0.8, zorder=3)
    ax.set_title(title, fontsize=14)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iros", required=True)
    ap.add_argument("--lung", required=True)
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    loftr = bv.make_matcher("loftr")
    scenes = [(bv.load_iros_sequence(args.iros, "stable_seq_000_part_0_dif_0"), 120, "Lung phantom"),
              (bv.load_iros_sequence(args.iros, "real_seq_000_part_0_dif_1"), 200, "Ex-vivo human lung"),
              (bv.load_lung_sequence(args.lung, "1"), 700, "Ex-vivo lung (JMRR)")]

    # ---------------- hero ----------------
    fig = plt.figure(figsize=(22, 6.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.04)
    for c, (seq, k, title) in enumerate(scenes):
        a, b = nth_frame(seq, k, gray=False), nth_frame(seq, k + 8, gray=False)
        p0, p1 = inlier_matches(seq, loftr, cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
        ax = fig.add_subplot(gs[0, c])
        flow_panel(ax, a, p0, p1, "#00e5a8", f"{title}\n{len(p0)} LoFTR inlier tracks")
    ax = fig.add_subplot(gs[0, 3], projection="3d")
    seq = scenes[1][0]
    f = os.path.join(args.raw, f"{seq.name}__loftr__s1.npz")
    if os.path.exists(f):
        _, Q, P = bv.trajectory_metrics(seq, dict(np.load(f)))
        SP = bv.metrics.align_sim3(Q, P)
        ax.plot(*Q[:, :3, 3].T, color="black", lw=3.2, label="EM ground truth")
        ax.plot(*SP[:, :3, 3].T, color="#ec4647", lw=2.6, label="LoFTR visual odometry")
        ax.legend(loc="upper left", fontsize=12)
        X = Q[:, :3, 3]
        c0 = X.mean(0)
        r = (X.max(0) - X.min(0)).max() / 2
        ax.set_xlim(c0[0] - r, c0[0] + r)
        ax.set_ylim(c0[1] - r, c0[1] + r)
        ax.set_zlim(c0[2] - r, c0[2] + r)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        ax.set_title("Bronchoscope trajectory, ex-vivo lung", fontsize=14)
    fig.suptitle("Bronchoscopy visual odometry: datasets, feature tracking and trajectory benchmark",
                 fontsize=20, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(args.out, "hero.png"))
    plt.close(fig)

    # ---------------- example matches ----------------
    methods = ["orb", "sift", "shitomasi", "superglue", "loftr"]
    matchers = {}
    for m in methods:
        try:
            matchers[m] = loftr if m == "loftr" else bv.make_matcher(m)
        except Exception:  # SuperGlue weights not available
            pass
    fig, axs = plt.subplots(len(scenes), len(matchers), figsize=(4.2 * len(matchers), 4.6 * len(scenes)))
    for r, (seq, k, title) in enumerate(scenes):
        a, b = nth_frame(seq, k, gray=False), nth_frame(seq, k + 15, gray=False)
        ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        for c, (m, M) in enumerate(matchers.items()):
            p0, p1 = inlier_matches(seq, M, ga, gb)
            flow_panel(axs[r, c], a, p0, p1, PALETTE[m], f"{bv.LABELS[m]}: {len(p0)} inliers", n=120)
        axs[r, 0].text(-40, 240, title, rotation=90, va="center", ha="center", fontsize=16, fontweight="bold")
    fig.suptitle("RANSAC inlier correspondences between frames 1 s apart", fontsize=19, fontweight="bold")
    fig.savefig(os.path.join(args.out, "example_matches.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
