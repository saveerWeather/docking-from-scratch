"""Compose the two-panel decoy-set figure.

(a) the fold and the crystal pose -- the answer the scoring function must rank
    first.
(b) the same view with the fold dropped back, the crystal pose kept, and three
    decoys added -- the field it has to rank it against.

Both panels come from one PyMOL camera and are cropped by the SAME box, so the
protein does not shift between them. Anything that moves between the panels is
a real difference, which is the only way a before/after pair reads honestly.
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results" / "figs_paper"
PM = Path("/tmp/pm")

DPI = 300
FULL_W = 6.5         # both columns
INK = "#1a1a1a"


def _grey(img):
    """Mean grey in 0..1, whatever the file's dtype."""
    g = img[..., :3].mean(axis=2)
    return g / 255.0 if g.max() > 1.5 else g


def main():
    a = plt.imread(PM / "panelA.png")
    b = plt.imread(PM / "panelB.png")

    # One crop for both: the union of what either panel draws.
    pad = 8
    ys_all, xs_all = [], []
    for img in (a, b):
        ys, xs = np.where(_grey(img) < 0.985)
        ys_all += [ys.min(), ys.max()]
        xs_all += [xs.min(), xs.max()]
    y0 = max(0, min(ys_all) - pad)
    y1 = min(a.shape[0], max(ys_all) + pad)
    x0 = max(0, min(xs_all) - pad)
    x1 = min(a.shape[1], max(xs_all) + pad)
    a = a[y0:y1, x0:x1]
    b = b[y0:y1, x0:x1]

    h, w = a.shape[:2]
    gap = 0.02
    pw = (1.0 - gap) / 2.0
    fig_h = FULL_W * pw * (h / w)

    fig = plt.figure(figsize=(FULL_W, fig_h))
    axes = [fig.add_axes([0.0, 0.0, pw, 1.0]),
            fig.add_axes([pw + gap, 0.0, pw, 1.0])]
    for ax, img, lab in zip(axes, (a, b), ("a", "b")):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.015, 0.985, lab, transform=ax.transAxes, fontsize=9,
                fontweight="bold", color=INK, va="top", ha="left")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fig_decoy_set.png"
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    print(f"-> {path}  ({w}x{h} per panel)")


if __name__ == "__main__":
    main()
