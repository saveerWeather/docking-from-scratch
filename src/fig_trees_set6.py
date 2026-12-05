"""Section N.  The two trees the paper quotes, and why the depth-2 tree is not
an explanation of Vina.

Fits on the TRUTH label (did the crystal pose really win), same folds and same
antisymmetric augmentation as everywhere else.

  - depth 2, drawn with sklearn's own plot_tree -> paper/figs/fig_tree_depth2.png
  - depth 4, printed, so its extension can be quoted
  - discrepancy analysis: the depth-2 tree and the published weights reach the
    same accuracy. Do they reach it the same way?

Trees are invariant to per-feature rescaling, so these are fit on the raw term
differences rather than standardised ones. The tree is identical and the
thresholds come out already in original term units.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "set6_paper_v2_joint"
FIGS = ROOT / "paper" / "figs"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]
PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
             "hydrophobic": -0.035069, "hbond": -0.587439}
W = np.array([PUBLISHED[t] for t in TERMS])

SEED, N_FOLDS, MIN_LEAF = 0, 5, 50


def build_pairs():
    poses = pd.read_csv(RESULTS / "pose_dataset_set6_v2.csv")
    selected = pd.read_csv(RESULTS / "set6_paper_v2" / "selected_poses.csv")
    df = poses.merge(selected, on=["code", "pose_id"], how="inner")
    blocks, owner, rmsds = [], [], []
    for code in sorted(df["code"].unique()):
        sub = df[df["code"] == code]
        crystal = sub[sub["pose_id"] == 0].drop_duplicates("code")
        decoys = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= 2.0)]
        if len(crystal) == 0 or len(decoys) == 0:
            continue
        Fc = np.column_stack([crystal["inter_" + t].values for t in TERMS])[0]
        Fd = np.column_stack([decoys["inter_" + t].values for t in TERMS])
        blocks.append(Fd - Fc)
        owner += [code] * len(decoys)
        rmsds += list(decoys["rmsd"].values)
    return np.vstack(blocks), np.array(owner), np.array(rmsds)


def augment(d):
    return (np.vstack([d, -d]),
            np.concatenate([np.ones(len(d)), np.zeros(len(d))]))


def make_folds(codes, n_folds, seed):
    rng = np.random.default_rng(seed)
    c = np.array(sorted(codes))
    rng.shuffle(c)
    return [list(c[i::n_folds]) for i in range(n_folds)]


def cwa(mask, owner):
    return float(pd.Series(mask).groupby(pd.Series(owner)).mean().mean())


def rank1(mask, owner):
    return float(pd.Series(mask).groupby(pd.Series(owner)).all().mean())


def oof_verdicts(dF, owner, depth):
    folds = make_folds(set(owner), N_FOLDS, SEED)
    pred = np.zeros(len(dF), dtype=bool)
    for fold in folds:
        te = np.isin(owner, fold)
        X, y = augment(dF[~te])
        m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF,
                                   random_state=SEED).fit(X, y)
        pred[te] = m.predict_proba(dF[te])[:, 1] > 0.5
    return pred


def fit_full(dF, depth):
    X, y = augment(dF)
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF,
                                  random_state=SEED).fit(X, y)


def print_tree(clf):
    t = clf.tree_
    lines = []

    def recurse(node, depth, prefix):
        f = int(t.feature[node])
        if f < 0:
            v = t.value[node][0]
            lines.append(f"{'  ' * depth}{prefix}leaf  "
                         f"P(crystal wins) = {v[1] / v.sum():.4f}  "
                         f"(n = {int(t.n_node_samples[node])})")
            return
        lines.append(f"{'  ' * depth}{prefix}{TERMS[f]} "
                     f"<= {t.threshold[node]:+.4f}")
        recurse(int(t.children_left[node]), depth + 1, "yes: ")
        recurse(int(t.children_right[node]), depth + 1, "no:  ")

    recurse(0, 0, "")
    return lines


def draw_depth2(clf, path):
    # Full text width. The leaf boxes need the room; at column width the
    # labels overflow their boxes at any legible font size.
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    plot_tree(clf, ax=ax, feature_names=TERMS,
              class_names=["decoy wins", "crystal wins"],
              filled=True, rounded=True, impurity=False, proportion=True,
              precision=2, fontsize=7)
    fig.savefig(path, dpi=400, facecolor="white", bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)


def main():
    dF, owner, rmsd = build_pairs()
    pub_ok = (dF @ W) > 0
    margin = dF @ W

    rows = []
    for depth in (2, 4):
        pred = oof_verdicts(dF, owner, depth)
        rows.append({"model": f"tree depth {depth}",
                     "pairwise": cwa(pred, owner),
                     "rank1": rank1(pred, owner)})
        if depth == 2:
            tree2_ok = pred
    rows.append({"model": "published weights",
                 "pairwise": cwa(pub_ok, owner), "rank1": rank1(pub_ok, owner)})
    A = pd.DataFrame(rows)
    print(A.to_string(index=False))

    clf2 = fit_full(dF, 2)
    clf4 = fit_full(dF, 4)
    FIGS.mkdir(parents=True, exist_ok=True)
    # The paper figure is drawn by src/fig_tree_dot_set6.py with graphviz;
    # plot_tree's boxes carry impurity, counts and probability vectors, which
    # is five lines of bookkeeping for a tree whose content is three
    # thresholds. Kept here as a cross-check, written to a separate file.
    draw_depth2(clf2, FIGS / "fig_tree_depth2_sklearn.png")
    print(f"\n-> {FIGS / 'fig_tree_depth2_sklearn.png'}")

    print("\nDEPTH 2 (thresholds in original term units)")
    print("\n".join(print_tree(clf2)))
    print("\nDEPTH 4")
    d4 = print_tree(clf4)
    print("\n".join(d4))

    # ------------------------------------------------ discrepancy analysis
    p_tree = cwa(tree2_ok, owner)
    p_pub = cwa(pub_ok, owner)
    chance = p_tree * p_pub + (1 - p_tree) * (1 - p_pub)
    observed = float((tree2_ok == pub_ok).mean())
    disagree = tree2_ok != pub_ok

    print("\nDISCREPANCY: depth-2 tree vs published weights")
    print(f"  tree pairwise {p_tree:.4f}, published {p_pub:.4f}")
    print(f"  agreement expected if independent: {chance:.4f}")
    print(f"  agreement observed:                {observed:.4f}")
    print(f"  excess over chance: {observed - chance:+.4f}")
    print(f"  disagreements: {int(disagree.sum())} "
          f"({disagree.mean():.4f} of 4,920)")
    print(f"    tree right, published wrong: "
          f"{int((disagree & tree2_ok).sum())}")
    print(f"    published right, tree wrong: "
          f"{int((disagree & pub_ok).sum())}")
    print(f"  median |published margin| on disagreements "
          f"{np.median(np.abs(margin[disagree])):.3f} "
          f"vs {np.median(np.abs(margin[~disagree])):.3f} on agreements")
    print(f"  median decoy RMSD on disagreements "
          f"{np.median(rmsd[disagree]):.3f} "
          f"vs {np.median(rmsd[~disagree]):.3f} on agreements")

    D = pd.DataFrame([{
        "tree_pairwise": p_tree, "published_pairwise": p_pub,
        "agreement_if_independent": chance, "agreement_observed": observed,
        "excess_over_chance": observed - chance,
        "n_disagree": int(disagree.sum()),
        "share_disagree": float(disagree.mean()),
        "tree_right_published_wrong": int((disagree & tree2_ok).sum()),
        "published_right_tree_wrong": int((disagree & pub_ok).sum()),
        "median_abs_margin_disagree": float(np.median(np.abs(margin[disagree]))),
        "median_abs_margin_agree": float(np.median(np.abs(margin[~disagree]))),
        "median_rmsd_disagree": float(np.median(rmsd[disagree])),
        "median_rmsd_agree": float(np.median(rmsd[~disagree])),
    }])

    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "N_tree_vs_published.csv", index=False)
    D.to_csv(OUT / "N_discrepancy.csv", index=False)
    (OUT / "N_depth4_structure.txt").write_text("\n".join(d4))
    print(f"\n-> {OUT / 'N_discrepancy.csv'}")


if __name__ == "__main__":
    main()
