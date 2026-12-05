"""Methods figure: how a crystal/decoy comparison becomes a training example.

Flat diagram, column width.  Two poses -> five term values each -> pairwise
difference -> depth-two tree -> predicted ranking, with the antisymmetric
copy shown as a second row feeding the same tree.
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results" / "figs_paper"
# Pose PDBs for the two thumbnails. Produce them first with:
#   python src/make_hbond_failure_poses.py --out results/poses_fig
PM = ROOT / "results" / "poses_fig"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]

INK = "#1a1a1a"
GREY = "#8a8a8a"
LINE = "#5a5a5a"
XTAL = "#1f5fa0"
DECOY = "#e6550d"
BOX = "#f2f2f2"
EDGE = "#b9b9b9"

FS = 5.6
FULL_W = 3.4


def box(ax, x, y, w, h, fc=BOX, ec=EDGE, lw=0.7, r=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw,
                                zorder=2))


def arrow(ax, x0, y0, x1, y1, lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=LINE, linewidth=lw,
                                shrinkA=0, shrinkB=0,
                                mutation_scale=7), zorder=3)


def vec(ax, x, y, w, h, color, label, sign=""):
    """A five-slot feature vector."""
    box(ax, x, y, w, h)
    n = len(TERMS)
    for i in range(n):
        xx = x + w * (i + 0.5) / n
        ax.plot([xx], [y + h * 0.62], marker="s", ms=2.4, color=color,
                zorder=4)
    ax.text(x + w / 2, y + h * 0.20, label, ha="center", va="center",
            fontsize=FS, color=INK, zorder=4)
    if sign:
        ax.text(x - 0.012, y + h / 2, sign, ha="right", va="center",
                fontsize=FS + 1.4, color=color, fontweight="bold", zorder=4)


def main():
    fig_h = FULL_W * 0.72
    fig = plt.figure(figsize=(FULL_W, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------------------------------------------------------- poses
    th_w, th_h = 0.145, 0.165
    px = 0.015
    for yy, col, name, img in ((0.78, XTAL, "crystal pose", "panelA.png"),
                               (0.56, DECOY, "decoy pose", "panelB.png")):
        f = PM / img
        if f.exists():
            im = plt.imread(f)
            g = im[..., :3].mean(axis=2)
            g = g / 255.0 if g.max() > 1.5 else g
            ys, xs = np.where(g < 0.985)
            im = im[ys.min():ys.max(), xs.min():xs.max()]
            ax.imshow(im, extent=(px, px + th_w, yy, yy + th_h),
                      aspect="auto", zorder=2)
        ax.add_patch(Rectangle((px, yy), th_w, th_h, fill=False,
                               edgecolor=col, linewidth=1.0, zorder=3))
        ax.text(px + th_w / 2, yy - 0.035, name, ha="center", va="center",
                fontsize=FS, color=col, zorder=4)

    # ------------------------------------------------- term value vectors
    vx, vw, vh = 0.235, 0.155, 0.072
    vec(ax, vx, 0.825, vw, vh, XTAL, "term values")
    vec(ax, vx, 0.605, vw, vh, DECOY, "term values")
    arrow(ax, px + th_w + 0.008, 0.862, vx - 0.006, 0.862)
    arrow(ax, px + th_w + 0.008, 0.642, vx - 0.006, 0.642)

    # ------------------------------------------------------- subtraction
    sx = 0.452
    ax.add_patch(plt.Circle((sx, 0.752), 0.026, facecolor="white",
                            edgecolor=LINE, linewidth=0.8, zorder=3))
    ax.text(sx, 0.752, "$-$", ha="center", va="center", fontsize=FS + 3,
            color=INK, zorder=4)
    arrow(ax, vx + vw + 0.006, 0.861, sx - 0.020, 0.772)
    arrow(ax, vx + vw + 0.006, 0.641, sx - 0.020, 0.732)

    # ------------------------------------------- the antisymmetric pair
    dx, dw, dh = 0.545, 0.175, 0.072
    vec(ax, dx, 0.800, dw, dh, "#444444", r"$\Delta F$", "+")
    vec(ax, dx, 0.655, dw, dh, "#444444", r"$-\Delta F$", "$-$")
    arrow(ax, sx + 0.027, 0.760, dx - 0.008, 0.836)
    arrow(ax, sx + 0.027, 0.745, dx - 0.008, 0.691)
    ax.text(dx + dw + 0.010, 0.836, "decoy\nis worse", ha="left",
            va="center", fontsize=FS - 0.6, color=GREY, linespacing=1.15)
    ax.text(dx + dw + 0.010, 0.691, "label\nflipped", ha="left",
            va="center", fontsize=FS - 0.6, color=GREY, linespacing=1.15)

    # --------------------------------------------- feature names, once
    ax.text(dx + dw / 2, 0.636, "  ".join(TERMS), ha="center", va="top",
            fontsize=FS - 1.8, color=GREY, zorder=4)

    # ------------------------------------------------------------- tree
    ty = 0.085
    rootx, rooty = 0.615, 0.455
    ax.plot([rootx], [rooty], marker="o", ms=5.5, color="#c9c9c9",
            markeredgecolor=LINE, markeredgewidth=0.7, zorder=4)
    ax.text(rootx, rooty + 0.045, "hbond", ha="center", va="bottom",
            fontsize=FS, color=INK, zorder=4)
    kids = [(0.455, ty + 0.145), (0.775, ty + 0.145)]
    for kx, ky in kids:
        ax.plot([rootx, kx], [rooty - 0.018, ky + 0.018], color=LINE,
                linewidth=0.8, zorder=3)
        ax.plot([kx], [ky], marker="o", ms=5.0, color="#c9c9c9",
                markeredgecolor=LINE, markeredgewidth=0.7, zorder=4)
        ax.text(kx, ky + 0.030, "repulsion", ha="center", va="bottom",
                fontsize=FS, color=INK, zorder=4)
        for s in (-1, 1):
            lx = kx + s * 0.080
            ax.plot([kx, lx], [ky - 0.016, ty + 0.030], color=LINE,
                    linewidth=0.7, zorder=3)
            ax.plot([lx], [ty + 0.018], marker="s", ms=3.6,
                    color="#e8e8e8", markeredgecolor=LINE,
                    markeredgewidth=0.6, zorder=4)
    # both rows feed the same tree
    for yy in (0.800, 0.655):
        arrow(ax, dx + dw * 0.72, yy - 0.004, rootx, rooty + 0.072, lw=0.7)
    ax.text(0.085, 0.300, "depth-two tree,", ha="left", va="center",
            fontsize=FS, color=INK)
    ax.text(0.085, 0.258, "one of 600 in", ha="left", va="center",
            fontsize=FS, color=INK)
    ax.text(0.085, 0.216, "the ensemble", ha="left", va="center",
            fontsize=FS, color=INK)

    ax.text(0.615, ty - 0.040, "predicted ranking", ha="center", va="center",
            fontsize=FS, color=INK)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fig_method_trees.png"
    fig.savefig(path, dpi=400, facecolor="white", bbox_inches="tight",
                pad_inches=0.015)
    plt.close(fig)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
