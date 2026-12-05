"""Draw the depth-2 tree as a clean diagram: thresholds and verdicts only.

sklearn's plot_tree prints impurity, sample counts and class-probability
vectors in every box, which is five lines of bookkeeping per node for a tree
whose whole content is three thresholds. This emits Graphviz dot directly and
renders it with the system `dot`, so the figure says only what the tree does.

Thresholds come from the fitted tree in src/fig_trees_set6.py, which is fit on
raw term differences, so they are already in original term units.
"""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figs"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]
SEED, MIN_LEAF = 0, 50

INK = "#1a1a1a"
CRYSTAL = "#1f5fa0"      # same blue as the crystal pose in the other figures
DECOY = "#e6550d"        # same orange as the decoys


def build_pairs():
    poses = pd.read_csv(RESULTS / "pose_dataset_set6_v2.csv")
    selected = pd.read_csv(RESULTS / "set6_paper_v2" / "selected_poses.csv")
    df = poses.merge(selected, on=["code", "pose_id"], how="inner")
    blocks = []
    for code in sorted(df["code"].unique()):
        sub = df[df["code"] == code]
        crystal = sub[sub["pose_id"] == 0].drop_duplicates("code")
        decoys = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= 2.0)]
        if len(crystal) == 0 or len(decoys) == 0:
            continue
        Fc = np.column_stack([crystal["inter_" + t].values for t in TERMS])[0]
        Fd = np.column_stack([decoys["inter_" + t].values for t in TERMS])
        blocks.append(Fd - Fc)
    return np.vstack(blocks)


def fit(dF, depth):
    X = np.vstack([dF, -dF])
    y = np.concatenate([np.ones(len(dF)), np.zeros(len(dF))])
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF,
                                  random_state=SEED).fit(X, y).tree_


def to_dot(tree):
    lines = [
        "digraph tree {",
        '  graph [ranksep=0.34, nodesep=0.30, bgcolor="white"];',
        f'  node  [shape=box, style="rounded,filled", fillcolor="white", '
        f'color="{INK}", penwidth=1.1, fontname="Helvetica", fontsize=11, '
        f'margin="0.12,0.07", height=0.30];',
        f'  edge  [color="{INK}", penwidth=1.0, arrowsize=0.6, '
        f'fontname="Helvetica", fontsize=9, fontcolor="{INK}"];',
    ]

    def emit(node, uid):
        feature = int(tree.feature[node])
        if feature < 0:
            counts = tree.value[node][0]
            crystal_wins = counts[1] > counts[0]
            label = "crystal" if crystal_wins else "decoy"
            color = CRYSTAL if crystal_wins else DECOY
            share = tree.n_node_samples[node] / tree.n_node_samples[0]
            lines.append(
                f'  {uid} [label="{label}\\n{share:.0%}", '
                f'fillcolor="{color}", color="{color}", fontcolor="white", '
                f'style="rounded,filled"];')
            return
        name = TERMS[feature]
        threshold = tree.threshold[node]
        # A threshold within rounding distance of zero is a sign test, and
        # printing "-0.02" invites the reader to think the number matters.
        if abs(threshold) < 0.1:
            text = f"{name} &lt; 0"
        else:
            text = f"{name} &lt; {threshold:+.1f}"
        lines.append(f'  {uid} [label=<{text}>];')
        left = f"{uid}L"
        right = f"{uid}R"
        emit(int(tree.children_left[node]), left)
        emit(int(tree.children_right[node]), right)
        lines.append(f'  {uid} -> {left} [label="yes"];')
        lines.append(f'  {uid} -> {right} [label="no"];')

    emit(0, "n")
    lines.append("}")
    return "\n".join(lines)


def main():
    dF = build_pairs()
    tree = fit(dF, 2)
    dot_source = to_dot(tree)

    FIGS.mkdir(parents=True, exist_ok=True)
    dot_path = FIGS / "fig_tree_depth2.dot"
    png_path = FIGS / "fig_tree_depth2.png"
    dot_path.write_text(dot_source)

    # -Gdpi makes dot render at print resolution rather than screen 96 dpi.
    subprocess.run(["dot", "-Tpng", "-Gdpi=600", str(dot_path),
                    "-o", str(png_path)], check=True)
    print(dot_source)
    print(f"\n-> {png_path}")


if __name__ == "__main__":
    main()
