"""Section M.  Distilling the published function with boosted trees.

Section L showed a single readable tree cannot reproduce Vina's verdicts:
depth 6 reaches fidelity 0.9193 against a constant predictor's 0.9394. Two
things could be responsible, and they have different meanings:

  1. CAPACITY.  One axis-aligned tree is too coarse for a linear boundary,
     and an ensemble of them would close the gap.
  2. TARGET.  The verdict throws away the margin. Vina's actual output is a
     real number, and a comparison decided by 0.001 is being graded the same
     as one decided by 10.

So two experiments:

  M1  GradientBoostingClassifier on Vina's VERDICT, swept over tree count,
      at depths 1 to 4. Does more capacity close the gap?
  M2  GradientBoostingRegressor on Vina's SCORE MARGIN itself, the continuous
      value dF @ W. R-squared, and the verdict fidelity implied by the sign
      of the predicted margin.

Same folds, same antisymmetric augmentation as everything else. All accuracy
out-of-fold over complexes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier,
                              GradientBoostingRegressor)

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT = RESULTS / "set6_paper_v2_joint"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]
PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
             "hydrophobic": -0.035069, "hbond": -0.587439}
W = np.array([PUBLISHED[t] for t in TERMS])

SEED, N_FOLDS, MIN_LEAF = 0, 5, 50
LEARNING_RATE = 0.08
N_TREES = 600
STAGES = [1, 2, 5, 10, 25, 50, 100, 200, 400, 600]
DEPTHS = [1, 2, 3, 4]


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


def make_folds(codes, n_folds, seed):
    rng = np.random.default_rng(seed)
    c = np.array(sorted(codes))
    rng.shuffle(c)
    return [list(c[i::n_folds]) for i in range(n_folds)]


def m1_classifier_sweep(dF, owner, vina):
    """Boosted classifier on Vina's verdict, staged over tree count."""
    folds = make_folds(set(owner), N_FOLDS, SEED)
    rows = []
    for depth in DEPTHS:
        oof = {n: np.zeros(len(dF)) for n in STAGES}
        for fold in folds:
            te = np.isin(owner, fold)
            tr = ~te
            s = scale_of(dF[tr])
            Ztr = dF[tr] / s
            X = np.vstack([Ztr, -Ztr])
            y = np.concatenate([vina[tr].astype(float),
                                (~vina[tr]).astype(float)])
            m = GradientBoostingClassifier(n_estimators=N_TREES,
                                           max_depth=depth,
                                           learning_rate=LEARNING_RATE,
                                           min_samples_leaf=MIN_LEAF,
                                           random_state=SEED).fit(X, y)
            wanted = set(STAGES)
            for i, sc in enumerate(m.staged_decision_function(dF[te] / s),
                                   start=1):
                if i in wanted:
                    oof[i][te] = sc.ravel()
        for n in STAGES:
            pred = oof[n] > 0
            rows.append({
                "depth": depth,
                "n_trees": n,
                "fidelity": float((pred == vina).mean()),
                "departures": int((pred != vina).sum()),
            })
            print(f"  depth {depth}  {n:4d} trees   fidelity "
                  f"{rows[-1]['fidelity']:.4f}   "
                  f"departures {rows[-1]['departures']}")
    return pd.DataFrame(rows)


def m2_regressor(dF, owner, margin, depth, n_trees):
    """Boosted regressor on Vina's continuous margin."""
    folds = make_folds(set(owner), N_FOLDS, SEED)
    pred = np.zeros(len(dF))
    for fold in folds:
        te = np.isin(owner, fold)
        tr = ~te
        s = scale_of(dF[tr])
        Ztr = dF[tr] / s
        X = np.vstack([Ztr, -Ztr])
        y = np.concatenate([margin[tr], -margin[tr]])
        m = GradientBoostingRegressor(n_estimators=n_trees, max_depth=depth,
                                      learning_rate=LEARNING_RATE,
                                      min_samples_leaf=MIN_LEAF,
                                      random_state=SEED).fit(X, y)
        pred[te] = m.predict(dF[te] / s)
    ss_res = float(((margin - pred) ** 2).sum())
    ss_tot = float(((margin - margin.mean()) ** 2).sum())
    return {
        "depth": depth,
        "n_trees": n_trees,
        "r2": 1.0 - ss_res / ss_tot,
        "rmse": float(np.sqrt(((margin - pred) ** 2).mean())),
        "sign_fidelity": float(((pred > 0) == (margin > 0)).mean()),
        "departures": int(((pred > 0) != (margin > 0)).sum()),
    }


def main():
    dF, owner = build_pairs()
    margin = dF @ W
    vina = margin > 0
    print(f"{len(dF)} comparisons over {len(set(owner))} complexes")
    print(f"Vina says 'decoy worse' in {vina.mean():.4f}; constant-predictor "
          f"fidelity floor {max(vina.mean(), 1 - vina.mean()):.4f}")
    print(f"margin: mean {margin.mean():+.4f}  sd {margin.std():.4f}  "
          f"median |margin| {np.median(np.abs(margin)):.4f}\n")

    print("M1  boosted CLASSIFIER on Vina's verdict")
    C = m1_classifier_sweep(dF, owner, vina)

    print("\nM2  boosted REGRESSOR on Vina's score margin")
    rows = []
    for depth in DEPTHS:
        for n in (50, 200, 600):
            rows.append(m2_regressor(dF, owner, margin, depth, n))
            r = rows[-1]
            print(f"  depth {depth}  {n:4d} trees   R2 {r['r2']:.4f}   "
                  f"rmse {r['rmse']:.4f}   sign fidelity "
                  f"{r['sign_fidelity']:.4f}   departures {r['departures']}")
    R = pd.DataFrame(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    C.to_csv(OUT / "M1_gbdt_verdict_fidelity.csv", index=False)
    R.to_csv(OUT / "M2_gbdt_margin_regression.csv", index=False)
    print(f"\n-> {OUT / 'M1_gbdt_verdict_fidelity.csv'}")
    print(f"-> {OUT / 'M2_gbdt_margin_regression.csv'}")


if __name__ == "__main__":
    main()
