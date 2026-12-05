"""Section L.  DISTILL the published function instead of fitting the truth.

Sections F, J and K all trained on whether the crystal pose really is better.
That asks the trees to out-perform Vina, which is not the goal. The goal is to
explain Vina. So here the label is Vina's OWN verdict -- sign of the published
weighted sum -- and accuracy becomes FIDELITY: how much of the published
function a readable tree reproduces.

Fidelity has a clean ceiling of 1.0 and a clean floor: the majority-class rate
of the published verdicts. Correctness against the crystal truth is reported
alongside, but it is a consequence here, not the objective.

Because the published score is linear, the antisymmetric partner -dF carries
exactly the negated verdict, so the augmentation stays label-consistent for
free.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT = RESULTS / "set6_paper_v2_joint"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]
PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
             "hydrophobic": -0.035069, "hbond": -0.587439}
W = np.array([PUBLISHED[t] for t in TERMS])

SEED, N_FOLDS, MIN_LEAF = 0, 5, 50
DEPTHS = [1, 2, 3, 4, 5, 6]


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


def augment_with_vina_labels(d):
    """X is [Z; -Z]; y is Vina's verdict on each, which negates with the input."""
    s = scale_of(d)
    Z = d / s
    vina_says_decoy_worse = (d @ W) > 0
    X = np.vstack([Z, -Z])
    y = np.concatenate([vina_says_decoy_worse.astype(float),
                        (~vina_says_decoy_worse).astype(float)])
    return X, y, s


def make_folds(codes, n_folds, seed):
    rng = np.random.default_rng(seed)
    c = np.array(sorted(codes))
    rng.shuffle(c)
    return [list(c[i::n_folds]) for i in range(n_folds)]


def cwa(mask, owner):
    return float(pd.Series(mask).groupby(pd.Series(owner)).mean().mean())


def rank1(mask, owner):
    return float(pd.Series(mask).groupby(pd.Series(owner)).all().mean())


def oof_predictions(dF, owner, depth):
    folds = make_folds(set(owner), N_FOLDS, SEED)
    pred = np.zeros(len(dF), dtype=bool)
    for fold in folds:
        te = np.isin(owner, fold)
        tr = ~te
        X, y, s = augment_with_vina_labels(dF[tr])
        m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF,
                                   random_state=SEED).fit(X, y)
        pred[te] = m.predict_proba(dF[te] / s)[:, 1] > 0.5
    return pred


def fit_full(dF, depth):
    X, y, s = augment_with_vina_labels(dF)
    m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF,
                               random_state=SEED).fit(X, y)
    return m.tree_, s


def walk(tree, sc):
    lines, level_features, repeats, counts = [], {}, [], {}

    def recurse(node, depth, prefix, path):
        f = int(tree.feature[node])
        if f < 0:
            v = tree.value[node][0]
            p = v[1] / v.sum()
            lines.append(f"{'  ' * depth}{prefix}leaf  "
                         f"P(Vina says decoy worse) = {p:.4f}  "
                         f"(n = {int(tree.n_node_samples[node])})")
            seen = {}
            for name in path:
                seen[name] = seen.get(name, 0) + 1
            repeats.append(max(seen.values()) if seen else 0)
            return
        name = TERMS[f]
        level_features.setdefault(depth, []).append(name)
        counts[name] = counts.get(name, 0) + 1
        lines.append(f"{'  ' * depth}{prefix}{name} "
                     f"<= {tree.threshold[node] * sc[f]:+.4f}")
        recurse(int(tree.children_left[node]), depth + 1, "yes: ", path + [name])
        recurse(int(tree.children_right[node]), depth + 1, "no:  ", path + [name])

    recurse(0, 0, "", [])
    return lines, level_features, (max(repeats) if repeats else 0), counts


def main():
    dF, owner = build_pairs()
    vina = (dF @ W) > 0
    truth_acc_of_vina = cwa(vina, owner)
    majority = max(vina.mean(), 1 - vina.mean())
    print(f"{len(dF)} comparisons over {len(set(owner))} complexes")
    print(f"TARGET = Vina's verdict.  It says 'decoy worse' in "
          f"{vina.mean():.4f} of comparisons, so the majority-class floor "
          f"for fidelity is {majority:.4f}.")
    print(f"Vina's own correctness against the crystal truth: "
          f"pairwise {truth_acc_of_vina:.4f}, rank-1 {rank1(vina, owner):.4f}, "
          f"5 parameters.\n")

    summary, structures = [], []
    for depth in DEPTHS:
        pred = oof_predictions(dF, owner, depth)
        tree, sc = fit_full(dF, depth)
        n_leaves = int((tree.feature < 0).sum())
        n_internal = tree.node_count - n_leaves
        lines, levels, max_repeat, counts = walk(tree, sc)

        fidelity = float((pred == vina).mean())
        summary.append({
            "depth": depth,
            "fidelity_oof": fidelity,
            "fidelity_cwa_oof": cwa(pred == vina, owner),
            "n_departures_from_vina": int((pred != vina).sum()),
            "truth_pairwise_oof": cwa(pred, owner),
            "truth_rank1_oof": rank1(pred, owner),
            "thresholds": n_internal,
            "leaf_values": n_leaves,
            "parameters": n_internal + n_leaves,
            "distinct_terms": len(counts),
            "max_repeats_on_one_path": max_repeat,
        })

        structures.append(f"\n{'=' * 60}\nDEPTH {depth}  "
                          f"({n_internal} thresholds + {n_leaves} leaves "
                          f"= {n_internal + n_leaves} parameters)  "
                          f"fidelity {fidelity:.4f}\n{'=' * 60}")
        for level in sorted(levels):
            structures.append(f"  level {level}: "
                              f"{pd.Series(levels[level]).value_counts().to_dict()}")
        structures.append("")
        structures += lines

    S = pd.DataFrame(summary)
    print(S.to_string(index=False))
    print("\n".join(structures))

    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "L_distill_vina_depths.csv", index=False)
    (OUT / "L_distill_vina_structures.txt").write_text("\n".join(structures))
    print(f"\n-> {OUT / 'L_distill_vina_depths.csv'}")
    print(f"-> {OUT / 'L_distill_vina_structures.txt'}")


if __name__ == "__main__":
    main()
