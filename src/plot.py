"""One figure: KL vs cluster-selection FLOPs per query, small multiples (dataset x tau).
Usage: python plot.py [gaussian|student3]"""
import os
import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
R = os.path.join(HERE, "..", "results")
C, D = 1024, 100
S_FL, SD_FL = C * D, C * D + C * D * D
COL = {"s2ls": "#257de0", "sd2ls": "#f47230", "h_s2ls": "#00b894", "h_sd2ls": "#6a4ce2", "trunc": "#8a8a8a"}
LAB = {"s2ls": "S-2LS (paper)", "sd2ls": "SD-2LS (paper)", "h_s2ls": "Exact head + S-2LS tail (ours)",
       "h_sd2ls": "Exact head + SD-2LS tail (ablation)", "trunc": "Truncated to head (baseline)"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main(noise="gaussian"):
    rep = json.load(open(f"{R}/summary_{noise}.json"))
    cells = {(c["kind"], c["tau"]): c for c in rep["cells"]}
    kinds, taus = ["balanced", "unbalanced"], ["0.05", "0.1", "0.2"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                         "xtick.color": TXT2, "ytick.color": TXT2, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True)
    for i, k in enumerate(kinds):
        for j, t in enumerate(taus):
            ax = axes[i, j]
            c = cells[(k, t)]
            ms = sorted(int(m) for m in c["head_flops"])
            hf = [c["head_flops"][str(m)] for m in ms]
            to_m = lambda x: [v / 1e6 for v in x]
            ax.axvline(SD_FL / 1e6, color=GRID, lw=1.5, zorder=0)
            for key, base in [("trunc", S_FL), ("h_s2ls", S_FL), ("h_sd2ls", SD_FL)]:
                ys = [c["curves"][key][str(m)] for m in ms]
                ax.plot(to_m([base + h for h in hf]), ys, color=COL[key], lw=2,
                        ls="--" if key == "trunc" else "-", marker="o", ms=3.5,
                        markeredgecolor="white", markeredgewidth=0.8, label=LAB[key])
            for key, x in [("s2ls", S_FL), ("sd2ls", SD_FL)]:
                y = sum(c[key]) / len(c[key])
                ax.plot([x / 1e6], [y], marker="D", ms=8, color=COL[key], markeredgecolor="white",
                        markeredgewidth=1.5, ls="none", label=LAB[key], zorder=5)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_ylim(1e-5, 3)
            ax.grid(True, color=GRID, lw=0.6, which="major")
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.set_title(f"{k} catalog, τ = {t}", color=TXT, fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel("KL(sampler ‖ exact softmax), nats")
            if i == 1:
                ax.set_xlabel("Cluster-selection cost, MFLOPs / query")
            ax.text(SD_FL / 1e6 * 0.92, 1.6e-5, "SD-2LS budget", color=TXT2, fontsize=7.5, ha="right")
    h, l = axes[0, 0].get_legend_handles_labels()
    order = [3, 4, 1, 2, 0]
    fig.legend([h[o] for o in order], [l[o] for o in order], loc="upper center", ncol=5, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.995), labelcolor=TXT)
    fig.suptitle(None)
    fig.text(0.01, 0.005, f"Synthetic GMM catalogs (N=1M, d=100, C=1024), {noise} clusters; mean of 3 seeds × 1000 queries. "
             "Head = top-m clusters by S-2LS weight, m ∈ {1,…,128}. Lower-left is better.",
             fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out = os.path.join(R, f"figure_{noise}.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
