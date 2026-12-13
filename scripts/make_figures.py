"""Summaries and figures from the raw benchmark results.

    python scripts/make_figures.py --iros /data/dataset --lung /data/data --raw results/raw
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from glob import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bronchovo as bv  # noqa: E402
from bronchovo.pose import OK  # noqa: E402

PALETTE = {"orb": "#257de0", "sift": "#f47230", "akaze": "#00b894", "brisk": "#f2a600",
           "freak": "#ee7fac", "shitomasi": "#008a17", "superglue": "#6a4ce2", "loftr": "#ec4647"}
GROUPS = ["phantom-easy", "phantom-difficult", "ex-vivo", "dynamic", "lung"]
GROUP_LABELS = {"phantom-easy": "Phantom\neasy", "phantom-difficult": "Phantom\ndifficult",
                "ex-vivo": "Ex-vivo\nhuman lung", "dynamic": "Phantom\nbreathing", "lung": "Ex-vivo lung\n(JMRR)"}
CATS = ["accurate", "degeneracy", "pose failure", "matching failure", "detection failure"]
CAT_COLORS = ["#008a17", "#f2a600", "#f47230", "#ec4647", "#8a8a8a"]

plt.rcParams.update({"font.size": 13, "font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.titlesize": 15, "axes.linewidth": 1.4,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white"})


def load_raw(raw):
    res = {}
    for f in glob(os.path.join(raw, "*.npz")):
        seq, m, s = os.path.basename(f)[:-4].split("__")
        res[(seq, m, int(s[1:]))] = dict(np.load(f))
    return res


def get_seq(name, args, cache={}):
    if name not in cache:
        cache[name] = (bv.load_lung_sequence(args.lung, name[5:]) if name.startswith("lung_")
                       else bv.load_iros_sequence(args.iros, name))
    return cache[name]


def summarise(res, args):
    methods = [m for m in bv.METHODS if any(k[1] == m for k in res)]
    seqs = sorted({k[0] for k in res})
    vo = defaultdict(lambda: defaultdict(list))
    trajs = {}
    for s in seqs:
        seq = get_seq(s, args)
        for m in methods:
            r = res.get((s, m, 1))
            if r is None:
                continue
            met, Q, P = bv.trajectory_metrics(seq, r)
            met["frames"] = len(Q)
            vo[(seq.group, m)]["all"].append(met)
            trajs[(s, m)] = (Q, P)
    vo_tab = {}
    for (g, m), d in vo.items():
        mets = d["all"]
        w = np.array([x["frames"] for x in mets], float)
        vo_tab[f"{g}|{m}"] = {k: float(np.average([x[k] for x in mets], weights=w))
                              for k in ("tracked", "ate_rmse", "rpe_trans_rmse", "rpe_rot_mean", "rpe_rot_std")}
        vo_tab[f"{g}|{m}"]["sequences"] = len(mets)

    pair_tab = {}
    for dsname, sel in (("IROS 2023 dataset", lambda s: not s.startswith("lung_")),
                        ("JMRR 2024 lung dataset", lambda s: s.startswith("lung_"))):
        for m in methods:
            for step in (1, 15):
                rs = [res[k] for k in res if k[1] == m and k[2] == step and sel(k[0])]
                if not rs:
                    continue
                cat = {k: np.concatenate([r[k] for r in rs]) for k in
                       ("status", "rot_err", "trans_err", "hom_rot", "hom_trans")}
                emax = np.maximum(cat["rot_err"], cat["trans_err"])
                fc = bv.failure_categories(cat["status"], cat["rot_err"], cat["trans_err"],
                                           cat["hom_rot"], cat["hom_trans"], tau=20)
                fps = np.average([float(r["match_fps"]) for r in rs], weights=[len(r["status"]) for r in rs])
                pair_tab[f"{dsname}|{m}|{step}"] = {
                    "pairs": int(len(emax)), "estimated": float((cat["status"] == OK).mean() * 100),
                    "curve": bv.success_curve(emax).tolist(),
                    "median_rot_err": float(np.nanmedian(cat["rot_err"])) if np.isfinite(cat["rot_err"]).any() else None,
                    "median_trans_err": float(np.nanmedian(cat["trans_err"])) if np.isfinite(cat["trans_err"]).any() else None,
                    "categories": fc, "pairs_per_s": float(fps)}
    return methods, vo_tab, pair_tab, trajs


def fig_vo_heatmaps(methods, vo_tab, out):
    groups = [g for g in GROUPS if any(f"{g}|{m}" in vo_tab for m in methods)]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw={"wspace": 0.05})
    for ax, key, title, cmap, fmt in ((axs[0], "tracked", "Tracked frames (%)", "Greens", "{:.0f}"),
                                      (axs[1], "ate_rmse", "ATE RMSE (mm)", "Oranges", "{:.1f}")):
        M = np.full((len(methods), len(groups)), np.nan)
        for i, m in enumerate(methods):
            for j, g in enumerate(groups):
                if f"{g}|{m}" in vo_tab and (key == "tracked" or vo_tab[f"{g}|{m}"]["tracked"] >= 50):
                    M[i, j] = vo_tab[f"{g}|{m}"][key]
        show = M if key == "tracked" else np.log10(M)
        ax.imshow(show, cmap=cmap, aspect="auto", vmin=np.nanmin(show), vmax=np.nanmax(show) * 1.05)
        for i in range(len(methods)):
            for j in range(len(groups)):
                if not np.isfinite(M[i, j]):
                    ax.text(j, i, "-", ha="center", va="center", fontsize=13, color="#8a8a8a")
                elif np.isfinite(M[i, j]):
                    v = show[i, j]
                    dark = (v - np.nanmin(show)) / max(np.nanmax(show) - np.nanmin(show), 1e-9) > 0.55
                    ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=13,
                            fontweight="bold", color="white" if dark else "black")
        ax.set_xticks(range(len(groups)), [GROUP_LABELS[g] for g in groups], fontsize=11)
        ax.set_yticks(range(len(methods)), [bv.LABELS[m] for m in methods] if key == "tracked" else [])
        ax.set_title(title)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Frame-to-frame visual odometry (IROS 2023 protocol)", fontsize=17, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)


def fig_success(methods, pair_tab, out):
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    for r, ds in enumerate(("IROS 2023 dataset", "JMRR 2024 lung dataset")):
        for c, step in enumerate((1, 15)):
            ax = axs[r, c]
            for m in methods:
                k = f"{ds}|{m}|{step}"
                if k in pair_tab:
                    ax.plot(bv.metrics.THRESHOLDS, pair_tab[k]["curve"], lw=3, color=PALETTE[m], label=bv.LABELS[m])
            ax.set_title(f"{ds}  -  {'consecutive frames' if step == 1 else 'frames 1 s apart'}", fontsize=13)
            ax.grid(alpha=0.3)
            if r == 1:
                ax.set_xlabel("Error threshold (deg)")
            if c == 0:
                ax.set_ylabel("Accurate pairs (%)")
    axs[0, 0].legend(ncol=2, fontsize=11, loc="upper left")
    fig.suptitle("Relative pose accuracy: max(rotation, translation-direction) error < threshold (JMRR 2024 protocol)",
                 fontsize=15, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)


def fig_failures(methods, pair_tab, out):
    fig, axs = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, ds in zip(axs, ("IROS 2023 dataset", "JMRR 2024 lung dataset")):
        left = np.zeros(len(methods))
        for ci, cat in enumerate(CATS):
            vals = np.array([pair_tab.get(f"{ds}|{m}|15", {"categories": {cat: 0}})["categories"][cat]
                             for m in methods])
            ax.barh(range(len(methods)), vals, left=left, color=CAT_COLORS[ci], edgecolor="white", lw=2,
                    label=cat.capitalize(), height=0.72)
            for i, (l, v) in enumerate(zip(left, vals)):
                if v > 7:
                    ax.text(l + v / 2, i, f"{v:.0f}", ha="center", va="center", color="white", fontsize=11,
                            fontweight="bold")
            left += vals
        ax.set_yticks(range(len(methods)), [bv.LABELS[m] for m in methods])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of frame pairs (%)")
        ax.set_title(ds)
    axs[1].legend(loc="upper center", bbox_to_anchor=(-0.1, -0.13), ncol=5, fontsize=12)
    fig.suptitle("Outcome of each frame pair 1 s apart (20 deg threshold)", fontsize=17, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)


def fig_speed(methods, pair_tab, out):
    v = [np.mean([pair_tab[k]["pairs_per_s"] for k in pair_tab if k.split("|")[1] == m]) for m in methods]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.bar(range(len(methods)), v, color=[PALETTE[m] for m in methods], width=0.7)
    for i, x in enumerate(v):
        ax.text(i, x * 1.08, f"{x:.0f}", ha="center", fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(range(len(methods)), [bv.LABELS[m].replace("+", "+\n") for m in methods], fontsize=11)
    ax.set_ylabel("Frame pairs per second")
    ax.set_title("Matching throughput (480x480, RTX 5090 for learned matchers)")
    fig.savefig(out)
    plt.close(fig)


def _set_equal(ax, X):
    c = X.mean(0)
    r = (X.max(0) - X.min(0)).max() / 2 * 1.05
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)


def fig_trajectories(trajs, vo_seq, out, picks):
    fig = plt.figure(figsize=(6 * len(picks), 6))
    for i, (seq, title) in enumerate(picks):
        ax = fig.add_subplot(1, len(picks), i + 1, projection="3d")
        Q = None
        for m in ("shitomasi", "superglue", "loftr"):
            if (seq, m) not in trajs:
                continue
            Q, P = trajs[(seq, m)]
            SP = bv.metrics.align_sim3(Q, P)
            ate = vo_seq[(seq, m)]
            ax.plot(*SP[:, :3, 3].T, color=PALETTE[m], lw=2.2, label=f"{bv.LABELS[m]} ({ate:.1f} mm)")
        if Q is None:
            continue
        ax.plot(*Q[:, :3, 3].T, color="black", lw=3, label="EM ground truth")
        ax.scatter(*Q[0, :3, 3], color="black", s=60)
        _set_equal(ax, Q[:, :3, 3])
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("x (mm)", labelpad=8)
        ax.set_ylabel("y (mm)", labelpad=8)
        ax.set_zlabel("z (mm)", labelpad=8)
        ax.legend(fontsize=10, loc="upper left")
    fig.suptitle("Estimated vs. ground-truth bronchoscope trajectories (ATE in legend)", fontsize=17,
                 fontweight="bold")
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iros", required=True)
    ap.add_argument("--lung", required=True)
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    res = load_raw(args.raw)
    methods, vo_tab, pair_tab, trajs = summarise(res, args)
    with open(os.path.join(args.results, "summary.json"), "w") as f:
        json.dump({"vo": vo_tab, "pairs": pair_tab}, f, indent=1)

    vo_seq = {}
    per_seq = {}
    for (s, m), (Q, P) in trajs.items():
        vo_seq[(s, m)] = bv.ate(Q, P)["ate_rmse"]
        per_seq.setdefault(s, {})[m] = vo_seq[(s, m)]
    with open(os.path.join(args.results, "ate_per_sequence.json"), "w") as f:
        json.dump(per_seq, f, indent=1)

    fig_vo_heatmaps(methods, vo_tab, os.path.join(args.out, "vo_tracking_ate.png"))
    fig_success(methods, pair_tab, os.path.join(args.out, "pose_success_curves.png"))
    fig_failures(methods, pair_tab, os.path.join(args.out, "failure_modes.png"))
    fig_speed(methods, pair_tab, os.path.join(args.out, "speed.png"))
    picks = [("stable_seq_000_part_0_dif_0", "Phantom (easy)"), ("real_seq_000_part_0_dif_1", "Ex-vivo human lung"),
             ("lung_1", "Ex-vivo lung (JMRR set 1)")]
    fig_trajectories(trajs, vo_seq, os.path.join(args.out, "trajectories.png"), picks)
    print(json.dumps({k: v for k, v in vo_tab.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()
