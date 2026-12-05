"""The four paper figures, 300 dpi PNG, sized for a two-column paper.

One visual style throughout: no titles inside the axes, axis labels only, light
grey gridlines, legible at 3.1 in wide.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scoring

ROOT = HERE.parent
RESULTS = ROOT / "results"
import argparse as _argparse
_ap = _argparse.ArgumentParser()
_ap.add_argument("--suffix", default="")
_args, _ = _ap.parse_known_args()
IN = RESULTS / f"set6_paper{_args.suffix}"
OUT = RESULTS / f"figs_paper{_args.suffix}"

COL_W = 3.1          # single column, inches
FULL_W = 6.5         # both columns
DPI = 300

TERMS = list(scoring.TERMS)

PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156,
             "repulsion": 0.840245, "hydrophobic": -0.035069,
             "hbond": -0.587439}

# One colour per term, held fixed across every figure so a term is the same
# colour wherever it appears.
COLOUR = {"gauss1": "#2b6cb0", "gauss2": "#63a9d6",
          "repulsion": "#c0504d", "hydrophobic": "#4c9a52",
          "hbond": "#8064a2"}

GRID = {"color": "#d9d9d9", "linewidth": 0.6}
TEXT = "#1a1a1a"


def style(ax):
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT, labelsize=7, width=0.8, length=3)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_fontsize(8)
    ax.yaxis.label.set_fontsize(8)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {path}")


# ------------------------------------------------------- 1. the five potentials

def fig_potentials():
    d = np.linspace(-1.0, 8.0, 1200)
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for t in TERMS:
        ax.plot(d, scoring.TERM_FUNCS[t](d), color=COLOUR[t], linewidth=1.6,
                label=t, solid_capstyle="round")
    ax.axvline(0.0, color="#999999", linewidth=0.7, linestyle=(0, (3, 3)),
               zorder=1)
    ax.set_xlabel("surface distance $d$ (Å)")
    ax.set_ylabel("unweighted term value")
    ax.set_xlim(-1.0, 8.0)
    ax.set_ylim(-0.05, 1.35)
    style(ax)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right",
              labelcolor=TEXT, handlelength=1.6, borderaxespad=0.2)
    save(fig, "fig_potentials.png")


# -------------------------------------------- 2. accuracy versus tree count

def fig_accuracy_vs_trees():
    """Two small panels, one metric each, no legend.

    The earlier version put four lines and a four-entry legend on one axis, so
    the reader had to match colour to line style to metric before reading
    anything. One metric per panel, each line labelled where it sits, removes
    the legend and the matching. It also fits one column, which keeps the
    figure on the page with the claim it supports.
    """
    C = pd.read_csv(IN / "F_boosting_curve.csv")
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.0), sharex=True)

    panels = [("pairwise_acc", "linear_pairwise_acc", "pairwise", (0.90, 1.0)),
              ("rank1", "linear_rank1", "rank-1", (0.40, 0.78))]
    for ax, (col, lincol, name, ylim) in zip(axes, panels):
        lin = float(C[lincol].iloc[0])
        ax.axhline(lin, color="#999999", linewidth=1.0, linestyle=(0, (4, 3)),
                   zorder=2)
        ax.plot(C["n_trees"], C[col], color=COLOUR["hbond"], marker="o",
                markersize=3.0, linewidth=1.6, zorder=3)
        ax.set_xscale("log")
        ax.set_ylim(*ylim)
        ax.set_ylabel(name)
        # below the dashed line and hard right, where the curve never goes
        ax.annotate("published weights", (620, lin), fontsize=6.2,
                    color="#777777", va="top", ha="right")
        style(ax)
    axes[1].set_xlabel("number of trees")
    axes[1].set_xticks([1, 10, 100, 600])
    axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].minorticks_off()
    fig.align_ylabels(axes)
    save(fig, "fig_accuracy_vs_trees.png")


# ------------------------------------------ 3. weight versus decisiveness

def fig_weight_vs_decisive():
    """Weight against DECISIVE RATE.

    The claim is about how often a term decides, so the y axis is the decisive
    rate, not the decisive-correct rate. The evidence that weight does not
    scale with decisiveness is carried by gauss1 and hydrophobic, whose weights
    differ by 1.5% and whose decisive rates differ by a factor of 3.7 -- two
    points at the same x, far apart in y. Nothing else is needed, so nothing
    else is drawn.
    """
    D = pd.read_csv(IN / "D_weight_vs_decisive.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for _, r in D.iterrows():
        t = r["term"]
        x = abs(r["published_weight"])
        y = 100.0 * r["frac_of_comparisons_decisive"]
        ax.scatter([x], [y], s=46, color=COLOUR[t], zorder=3,
                   edgecolor="white", linewidth=0.8)
        if t == "gauss1":
            dx, dy, ha, va = 1.35, 0, "left", "center"
        elif t == "hydrophobic":
            dx, dy, ha, va = 1.35, 0, "left", "center"
        elif t == "repulsion":
            dx, dy, ha, va = 1.0, 2.2, "right", "bottom"
        else:
            dx, dy, ha, va = 1.0, 2.2, "center", "bottom"
        ax.annotate(t, (x * dx, y + dy), fontsize=6.8, color=TEXT,
                    ha=ha, va=va)
    ax.set_xscale("log")
    ax.set_xlabel("$|$published weight$|$")
    ax.set_ylabel("comparisons decided (%)")
    ax.set_xlim(0.003, 3.0)
    ax.set_ylim(0, 27)
    style(ax)
    save(fig, "fig_weight_vs_decisive.png")


# ----------------------------------------------------- 4. root split shares

def fig_root_splits():
    S = pd.read_csv(IN / "F_root_bootstraps.csv")
    S = S.set_index("term").reindex(TERMS).reset_index()
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    y = np.arange(len(S))[::-1]
    ax.barh(y, 100.0 * S["root_share_depth1_200boot"],
            color=[COLOUR[t] for t in S["term"]], height=0.62, zorder=3)
    for yi, v in zip(y, 100.0 * S["root_share_depth1_200boot"]):
        if v > 0:
            ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=7,
                    color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(S["term"], fontsize=7.5)
    ax.set_xlabel("share of root splits across 200 bootstraps (%)")
    ax.set_xlim(0, 100)
    ax.grid(True, axis="x", **GRID)
    ax.grid(False, axis="y")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=TEXT, labelsize=7, width=0.8, length=3)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.label.set_color(TEXT)
    ax.xaxis.label.set_fontsize(8)
    save(fig, "fig_root_splits.png")


def main():
    print("figures:")
    fig_potentials()
    fig_accuracy_vs_trees()
    fig_weight_vs_decisive()
    fig_root_splits()


if __name__ == "__main__":
    main()
