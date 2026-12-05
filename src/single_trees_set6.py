"""Section K.  Single decision trees at depths 2-6 on the set 6 comparisons.

Same antisymmetric augmentation and the same complex-level folds as the
boosted ensemble, so the numbers sit on the same axis as section F.

For each depth: out-of-fold pairwise and rank-1 accuracy, parameter count
(thresholds + leaf values) against the published function's five weights,
agreement with the published weights over all 4,920 comparisons, which
features appear at each level, how often a feature repeats along a
root-to-leaf path, and the full tree printed as an indented structure with
thresholds in original term units.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "set6_paper_v2_joint"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]
PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
             "hydrophobic": -0.035069, "hbond": -0.587439}
W = np.array([PUBLISHED[t] for t in TERMS])

SEED = 0
N_FOLDS = 5
MIN_LEAF = 50
DEPTHS = [2, 3, 4, 5, 6]


def build_pairs():
    poses = pd.read_csv(RESULTS / "pose_dataset_set6_v2.csv")
    selected = pd.read_csv(RESULTS / "set6_paper_v2" / "selected_poses.csv")
    df = poses.merge(selected, on=["code", "pose_id"], how="inner")
    blocks, owner = [], []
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
    return np.vstack(blocks), np.array(owner)


def scale_of(d):
    s = np.abs(d).std(axis=0)
    s[s == 0] = 1.0
    return s


def augment(Z):
    return (np.vstack([Z, -Z]),
            np.concatenate([np.ones(len(Z)), np.zeros(len(Z))]))


def make_folds(codes, n_folds, seed):
    rng = np.random.default_rng(seed)
    c = np.array(sorted(codes))
    rng.shuffle(c)
    return [list(c[i::n_folds]) for i in range(n_folds)]


def complex_weighted_accuracy(correct, owner):
    return float(pd.Series(correct).groupby(pd.Series(owner)).mean().mean())


def rank1(correct, owner):
    return float(pd.Series(correct).groupby(pd.Series(owner)).all().mean())


def oof_verdicts(dF, owner, depth):
    """Out-of-fold: did the tree rank the crystal pose ahead of the decoy?"""
    folds = make_folds(set(owner), N_FOLDS, SEED)
    verdict = np.zeros(len(dF), dtype=bool)
    for fold in folds:
        te = np.isin(owner, fold)
        tr = ~te
        sc = scale_of(dF[tr])
        X, y = augment(dF[tr] / sc)
        m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF,
                                   random_state=SEED).fit(X, y)
        p = m.predict_proba(dF[te] / sc)[:, 1]
        verdict[te] = p > 0.5
    return verdict


def fit_full(dF, depth):
    sc = scale_of(dF)
    X, y = augment(dF / sc)
    m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF,
                               random_state=SEED).fit(X, y)
    return m.tree_, sc


def walk(tree, sc):
    """Return (lines, per_level_features, max_repeat_on_a_path, counts)."""
    lines = []
    level_features = {}
    repeats = []
    feature_counts = {}

    def recurse(node, depth, prefix, path):
        f = int(tree.feature[node])
        if f < 0:
            counts = tree.value[node][0]
            p = counts[1] / counts.sum()
            n_here = int(tree.n_node_samples[node])
            lines.append(f"{'  ' * depth}{prefix}leaf  "
                         f"P(decoy worse) = {p:.4f}  (n = {n_here})")
            seen = {}
            for name in path:
                seen[name] = seen.get(name, 0) + 1
            repeats.append(max(seen.values()) if seen else 0)
            return
        name = TERMS[f]
        thr = tree.threshold[node] * sc[f]
        level_features.setdefault(depth, []).append(name)
        feature_counts[name] = feature_counts.get(name, 0) + 1
        lines.append(f"{'  ' * depth}{prefix}{name} <= {thr:+.4f}")
        recurse(int(tree.children_left[node]), depth + 1, "yes: ",
                path + [name])
        recurse(int(tree.children_right[node]), depth + 1, "no:  ",
                path + [name])

    recurse(0, 0, "", [])
    return lines, level_features, (max(repeats) if repeats else 0), feature_counts


def main():
    dF, owner = build_pairs()
    published_ok = (dF @ W) > 0
    print(f"{len(dF)} comparisons over {len(set(owner))} complexes")
    print(f"published weights: pairwise "
          f"{complex_weighted_accuracy(published_ok, owner):.4f}  "
          f"rank-1 {rank1(published_ok, owner):.4f}  "
          f"parameters 5\n")

    summary = []
    structure_lines = []
    for depth in DEPTHS:
        tree_ok = oof_verdicts(dF, owner, depth)
        tree, sc = fit_full(dF, depth)

        n_nodes = tree.node_count
        n_leaves = int((tree.feature < 0).sum())
        n_internal = n_nodes - n_leaves
        n_params = n_internal + n_leaves

        same = tree_ok == published_ok
        disagree = ~same
        tree_right_only = int((disagree & tree_ok).sum())
        pub_right_only = int((disagree & published_ok).sum())

        lines, level_features, max_repeat, counts = walk(tree, sc)

        summary.append({
            "depth": depth,
            "pairwise_oof": complex_weighted_accuracy(tree_ok, owner),
            "rank1_oof": rank1(tree_ok, owner),
            "internal_nodes_thresholds": n_internal,
            "leaves_values": n_leaves,
            "parameters": n_params,
            "agree_with_published": float(same.mean()),
            "n_disagree": int(disagree.sum()),
            "tree_right_where_disagree": tree_right_only,
            "published_right_where_disagree": pub_right_only,
            "distinct_features_used": len(counts),
            "max_repeats_of_a_feature_on_one_path": max_repeat,
        })

        structure_lines.append(f"\n{'=' * 60}\nDEPTH {depth}  "
                               f"({n_internal} thresholds + {n_leaves} leaves "
                               f"= {n_params} parameters)\n{'=' * 60}")
        for level in sorted(level_features):
            tally = pd.Series(level_features[level]).value_counts().to_dict()
            structure_lines.append(f"  level {level}: {tally}")
        structure_lines.append("")
        structure_lines += lines

    S = pd.DataFrame(summary)
    print(S.to_string(index=False))
    print("\n".join(structure_lines))

    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "K_single_tree_depths.csv", index=False)
    (OUT / "K_single_tree_structures.txt").write_text(
        "\n".join(structure_lines))
    print(f"\n-> {OUT / 'K_single_tree_depths.csv'}")
    print(f"-> {OUT / 'K_single_tree_structures.txt'}")


if __name__ == "__main__":
    main()
