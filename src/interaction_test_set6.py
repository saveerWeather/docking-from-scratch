"""Section J4.  Is the hbond -> repulsion tree a real interaction, or just an
additive boundary drawn in two steps?

A depth-two tree with hbond at the root and repulsion on both children gives a
2x2 cell structure.  That LOOKS conditional: the tree asks about hydrogen
bonding first and about steric overlap second.  But a two-step question is only
a genuine interaction if the answer to the second question depends on the
answer to the first.  Two sharper tests:

  (a) do the two children use DIFFERENT repulsion thresholds?
  (b) are the four leaf values NON-ADDITIVE?  Additivity means

          v(lo,lo) + v(hi,hi) == v(lo,hi) + v(hi,lo)

      and any departure from it is an interaction that no weighted sum of the
      two features can represent.  A residual of zero means the tree is
      computing "is hbond better" plus "is repulsion better" and adding them,
      which is exactly a linear scoring function with two nonzero weights.

MIRROR SYMMETRY WARNING, which is why test (a) alone proves nothing.  The
training data is antisymmetrically augmented (every dF appears alongside -dF
with the label flipped) and the measured root threshold is ~0.  The right
subtree is therefore the mirror image of the left subtree.  That FORCES the two
child thresholds to satisfy tR ~ -tL, and it FORCES the leaf values to be
antisymmetric.  Opposite-signed child thresholds are a property of the
augmentation, not evidence of anything the tree learned.  Non-additivity is the
only one of the two tests that can distinguish the hypotheses.

Writes results/set6_paper_v2_joint/J4_full_tree_cells.csv and
results/set6_paper_v2_joint/J4_bootstrap.csv.  Nothing existing is overwritten.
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
PUBLISHED = {
    "gauss1": -0.035579,
    "gauss2": -0.005156,
    "repulsion": 0.840245,
    "hydrophobic": -0.035069,
    "hbond": -0.587439,
}
W = np.array([PUBLISHED[t] for t in TERMS])
K_HBOND = TERMS.index("hbond")
K_REPULSION = TERMS.index("repulsion")

N_BOOTSTRAP = 200
MIN_SAMPLES_LEAF = 50
ADDITIVITY_TOLERANCE = 0.05


def build_pairs():
    """The same 4,920 crystal/decoy comparisons the rest of the paper uses.

    Section D's selected_poses.csv is the authority on which poses are in the
    reported set, so it is joined in rather than re-deriving the selection.
    """
    poses = pd.read_csv(RESULTS / "pose_dataset_set6_v2.csv")
    selected = pd.read_csv(RESULTS / "set6_paper_v2" / "selected_poses.csv")
    df = poses.merge(selected, on=["code", "pose_id"], how="inner")

    dF_blocks = []
    owner = []
    for code in sorted(df["code"].unique()):
        sub = df[df["code"] == code]
        crystal = sub[sub["pose_id"] == 0].drop_duplicates("code")
        decoys = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= 2.0)]
        if len(crystal) == 0 or len(decoys) == 0:
            continue
        F_crystal = np.column_stack(
            [crystal["inter_" + t].values for t in TERMS])[0]
        F_decoys = np.column_stack(
            [decoys["inter_" + t].values for t in TERMS])
        dF_blocks.append(F_decoys - F_crystal)
        owner += [code] * len(decoys)
    return np.vstack(dF_blocks), np.array(owner)


def fit_depth_two(dF):
    """Standardize, antisymmetrically augment, fit one depth-two tree.

    Returns the sklearn tree_ object and the per-feature scale factors, so
    thresholds can be converted back into the original term units.
    """
    scale = np.abs(dF).std(axis=0)
    scale[scale == 0] = 1.0
    Z = dF / scale
    X = np.vstack([Z, -Z])
    y = np.concatenate([np.ones(len(Z)), np.zeros(len(Z))])
    clf = DecisionTreeClassifier(max_depth=2,
                                 min_samples_leaf=MIN_SAMPLES_LEAF,
                                 random_state=0)
    clf.fit(X, y)
    return clf.tree_, scale


def leaf_cells(tree, lo_node, hi_node):
    """P(decoy ranked worse) in each of the four (hbond side, repulsion side) cells."""
    cells = {}
    for hbond_side, node in (("lo", lo_node), ("hi", hi_node)):
        children = (("lo", tree.children_left[node]),
                    ("hi", tree.children_right[node]))
        for repulsion_side, child in children:
            counts = tree.value[child][0]
            cells[(hbond_side, repulsion_side)] = float(
                counts[1] / counts.sum())
    return cells


def additivity_residual(cells):
    """Zero means a weighted sum could reproduce the 2x2 cell structure exactly."""
    return ((cells[("lo", "lo")] + cells[("hi", "hi")])
            - (cells[("lo", "hi")] + cells[("hi", "lo")]))


def main():
    dF, owner = build_pairs()
    print(f"{len(dF)} comparisons over {len(set(owner))} complexes")

    # ------------------------------------------------ the full-data tree
    tree, scale = fit_depth_two(dF)
    root_feature = TERMS[tree.feature[0]]
    root_threshold = tree.threshold[0] * scale[tree.feature[0]]
    lo_node = tree.children_left[0]
    hi_node = tree.children_right[0]

    print("\nFULL-DATA depth-2 tree")
    print(f"  root: {root_feature} <= {root_threshold:+.4f}  (original units)")
    child_info = {}
    for label, node in (("lo", lo_node), ("hi", hi_node)):
        feature = tree.feature[node]
        threshold = tree.threshold[node] * scale[feature]
        child_info[label] = (TERMS[feature], threshold)
        print(f"  {label} child: {TERMS[feature]} <= {threshold:+.4f}")

    cells = leaf_cells(tree, lo_node, hi_node)
    print("\n  leaf P(decoy ranked worse), cell = (hbond side, repulsion side):")
    for key, value in cells.items():
        print(f"    {key}: {value:.4f}")

    residual = additivity_residual(cells)
    print(f"\n  additivity residual = {residual:+.4f}")
    print("  (0 means perfectly additive -> a weighted sum reproduces it)")

    full_rows = []
    for (hbond_side, repulsion_side), value in cells.items():
        full_rows.append({
            "hbond_side": hbond_side,
            "repulsion_side": repulsion_side,
            "p_decoy_ranked_worse": value,
        })
    full = pd.DataFrame(full_rows)
    full["root_feature"] = root_feature
    full["root_threshold_original_units"] = root_threshold
    full["lo_child_feature"] = child_info["lo"][0]
    full["lo_child_threshold_original_units"] = child_info["lo"][1]
    full["hi_child_feature"] = child_info["hi"][0]
    full["hi_child_threshold_original_units"] = child_info["hi"][1]
    full["additivity_residual"] = residual

    # ------------------------------------------------ bootstrap over complexes
    rng = np.random.default_rng(0)
    unique_codes = np.array(sorted(set(owner)))
    rows = []
    for _ in range(N_BOOTSTRAP):
        picked = rng.choice(unique_codes, size=len(unique_codes), replace=True)
        index = np.concatenate([np.where(owner == c)[0] for c in picked])
        boot_tree, boot_scale = fit_depth_two(dF[index])

        # Only trees with the hbond/repulsion/repulsion shape are comparable.
        if boot_tree.feature[0] < 0:
            continue
        if TERMS[boot_tree.feature[0]] != "hbond":
            continue
        L = boot_tree.children_left[0]
        H = boot_tree.children_right[0]
        if boot_tree.feature[L] < 0 or boot_tree.feature[H] < 0:
            continue
        if TERMS[boot_tree.feature[L]] != "repulsion":
            continue
        if TERMS[boot_tree.feature[H]] != "repulsion":
            continue

        boot_cells = leaf_cells(boot_tree, L, H)
        rows.append({
            "root_thr": boot_tree.threshold[0] * boot_scale[K_HBOND],
            "lo_child_thr": boot_tree.threshold[L] * boot_scale[K_REPULSION],
            "hi_child_thr": boot_tree.threshold[H] * boot_scale[K_REPULSION],
            "additivity_residual": additivity_residual(boot_cells),
        })

    B = pd.DataFrame(rows)
    n_nonadditive = int((B["additivity_residual"].abs()
                         > ADDITIVITY_TOLERANCE).sum())
    n_opposite_sign = int((np.sign(B["lo_child_thr"])
                           != np.sign(B["hi_child_thr"])).sum())

    print(f"\nBOOTSTRAP ({len(B)} of {N_BOOTSTRAP} trees have the "
          f"hbond root + repulsion on both sides shape)")
    print(B.describe().loc[["mean", "50%", "std", "min", "max"]]
          .round(4).to_string())
    print(f"\n  |additivity residual| > {ADDITIVITY_TOLERANCE} in "
          f"{n_nonadditive} / {len(B)} trees")
    print(f"  child thresholds opposite in sign in "
          f"{n_opposite_sign} / {len(B)} trees")

    OUT.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT / "J4_full_tree_cells.csv", index=False)
    B.to_csv(OUT / "J4_bootstrap.csv", index=False)
    print(f"\n-> {OUT / 'J4_full_tree_cells.csv'}")
    print(f"-> {OUT / 'J4_bootstrap.csv'}")


if __name__ == "__main__":
    main()
