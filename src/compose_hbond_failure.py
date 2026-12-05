"""Compose the two-panel hbond-failure figure.

(a) 1G9V's crystal pose and the single hydrogen bond the term rewards it for.
(b) decoy 36 in the same view, with the five it picks up instead.

One shared crop for both panels, as in compose_decoy_figure.py, so the protein
does not shift and anything that moves between the panels is a real
difference.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results" / "figs_paper"

DPI = 300
FULL_W = 3.4          # single column
INK = "#1a1a1a"


def _grey(img):
    g = img[..., :3].mean(axis=2)
    return g / 255.0 if g.max() > 1.5 else g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", required=True)
    args = ap.parse_args()
    PM = Path(args.panels)

    a = plt.imread(PM / "panelA.png")
    b = plt.imread(PM / "panelB.png")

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
    a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]

    h, w = a.shape[:2]
    # A wider gutter and inset panels: at a hairline gap the two renders read
    # as one continuous scene, because the receptor is identical in both.
    gap = 0.085
    pw = (1.0 - gap) / 2.0
    fig_h = FULL_W * pw * (h / w)

    fig = plt.figure(figsize=(FULL_W, fig_h))
    axes = [fig.add_axes([0.0, 0.0, pw, 1.0]),
            fig.add_axes([pw + gap, 0.0, pw, 1.0])]
    for ax in axes:
        ax.set_facecolor("white")
    # The figure's point is a COUNT, so state it rather than making the
    # reader tally dashes.  Panel (a) does contain one bond -- no failing
    # complex has a crystal pose with zero -- and the label is what keeps
    # that from reading as "both panels have bonds".
    notes = [("a", "crystal pose", "1 contact", "hbond = 0.31", "#1f5fa0"),
             ("b", "decoy, 9.9 \u00c5 RMSD", "5 contacts", "hbond = 1.84",
              "#c0490a")]
    for ax, img, (lab, who, cnt, val, col) in zip(axes, (a, b), notes):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.02, 0.985, lab, transform=ax.transAxes, fontsize=9,
                fontweight="bold", color=INK, va="top", ha="left")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "fig_hbond_failure.png"
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    print(f"-> {path}  ({w}x{h} per panel)")


if __name__ == "__main__":
    main()
