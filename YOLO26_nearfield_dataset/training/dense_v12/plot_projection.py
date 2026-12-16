"""Reproduce the manuscript's projection controls from archived V9 CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "dense_v9" / "results"
INK, BLUE, TEAL, ORANGE = "#172F46", "#476489", "#00786D", "#B34E1C"


def rows(name):
    with (DATA / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def build():
    control = rows("control.csv")
    contrasts = {(r["split"], r["baseline"]): r for r in rows("paired.csv")
                 if r["metric"] == "pair_exact1"}
    counts = {(r["split"], r["method"]): r for r in rows("summary.csv")
              if r["group"] == "pair"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9AADBE",
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "ytick.color": INK, "xtick.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8, 6.15))
    left, right, bottom = fig.subplot_mosaic(
        [["a", "b"], ["c", "c"]], gridspec_kw={"height_ratios": [1, 1.12]}).values()
    fig.subplots_adjust(left=.19, right=.96, bottom=.10, top=.93, wspace=.36, hspace=.74)
    for ax, case, name, xlabel, color in [
        (left, "shift", "a   Single-source shift", "Shift (px)", BLUE),
        (right, "second", "b   Added weak source", "Separation (px)", TEAL)
    ]:
        selection = [r for r in control if r["condition"] == case]
        x = [float(r["px"]) for r in selection]
        y = [float(r["norm_fraction"]) for r in selection]
        ax.plot(x, y, "o-", color=color, ms=5, lw=1.5)
        ax.set_title(name, loc="left", fontweight="bold", fontsize=11, pad=10)
        ax.set(xlabel=xlabel, ylim=(0, 1.05), yticks=[0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#E5EAEE")
    left.set(xticks=[0, .2, .4, .6, .8], ylabel="Residual norm retained")
    right.set(xticks=range(0,13,2))
    left.annotate("3.0% at 0.1 px", (.1,.02993), (.04,.43),
                  arrowprops=dict(arrowstyle="-",color=BLUE),color=BLUE)
    right.annotate("93.6% at 6 px", (6,.93648), (4,.55),
                   arrowprops=dict(arrowstyle="-",color=TEAL),color=TEAL)
    bottom.set_title("c   Change in complete pair localization with projection",
                     loc="left", fontsize=11, fontweight="bold", pad=11)
    for i, (key, name, color) in enumerate([("gain", "Fit gain", INK),
                                          ("no_shape", "Without shape derivatives", ORANGE),
                                          ("raw", "Without projection", TEAL)]):
        for j, split in enumerate(["standard", "stress", "direct"]):
            r = contrasts[split, key]
            mid, lo, hi = [float(r[k]) for k in ["delta_pp", "low", "high"]]
            test, base = counts[split, "projected"], counts[split, key]
            assert int(test["frames"]) == int(base["frames"])
            delta = 100*(int(test["exact1"])-int(base["exact1"]))/int(test["frames"])
            if abs(delta-mid) > .000051:
                raise ValueError((split, key))
            bottom.errorbar(mid, j+.22*(i-1), xerr=[[mid-lo], [hi-mid]], fmt="o",
                            ms=5, color=color, lw=1.45, capsize=3, label=name if not j else None)
    bottom.axvline(0, ls="--", lw=1, color="#536E7E")
    bottom.set(yticks=range(3), yticklabels=["Standard", "Stress", "Direct integral"],
               ylim=(2.47, -.97), xlim=(-8, 56),
               xlabel="Full projection minus comparator (percentage points)")
    bottom.legend(loc="upper center", ncol=3, frameon=False, fontsize=9,
                  handletextpad=.2, columnspacing=1.15)
    bottom.grid(axis="x", color="#E5EAEE")
    for ax in [left, right, bottom]:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output PNG or PDF")
    args = parser.parse_args()
    build().savefig(args.output, dpi=240, bbox_inches="tight")
