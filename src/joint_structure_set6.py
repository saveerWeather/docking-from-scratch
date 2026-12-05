"""Phase two, structural questions the accuracy curve cannot answer.

Section D establishes that hbond gates the decision. That is phase one's
result restated, not a structural claim. Three things here are structural:

1. SECOND SPLITS. In trees that root on hbond, do the two children consult the
   SAME term or DIFFERENT ones? Different terms on the two sides is
   conditional structure -- "when the hbond difference is large consult X,
   when it is small consult Y" -- which a weighted sum cannot represent. The
   same term on both sides means the tree is approximating a linear boundary
   and there is no hierarchy to report.

2. WHAT THE ENSEMBLE FIXES. Of the 298 comparisons the published weights get
   wrong, how many does the ensemble get right, and are they the
   repulsion-driven failures from phase one? If so, phase two closes phase
   one's loop.

3. CONTEXT-DEPENDENT WEIGHTS. Split at the root threshold and refit the five
   weights on each side. If repulsion's effective weight differs materially
   between the sides, "the trade-off varies by context" becomes measured
   rather than inferred.

Everything runs on the SAME 4,920 comparisons, same folds, same tree
hyperparameters as paper_numbers_set6.py.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
RESULTS = ROOT / "results"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]
PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
             "hydrophobic": -0.035069, "hbond": -0.587439}
W = np.array([PUBLISHED[t] for t in TERMS])
KH = TERMS.index("hbond")
KR = TERMS.index("repulsion")

SEED, N_FOLDS = 0, 5
LEARNING_RATE, N_TREES, TREE_DEPTH = 0.08, 600, 2
MIN_LEAF = 50
N_BOOT = 200
DECOY_MIN_RMSD = 2.0


def say(m=""):
    print(m, flush=True)


def build(suffix):
    df = pd.read_csv(RESULTS / f"pose_dataset_set6{suffix}.csv")
    sel = pd.read_csv(RESULTS / f"set6_paper{suffix}" / "selected_poses.csv")
    df = df.merge(sel, on=["code", "pose_id"], how="inner")
    dF, owner = [], []
    for code in sorted(df["code"].unique()):
        sub = df[df["code"] == code]
        nat = sub[sub["pose_id"] == 0].drop_duplicates("code")
        dec = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= DECOY_MIN_RMSD)]
        if len(nat) == 0 or len(dec) == 0:
            continue
        Fn = np.column_stack([nat["inter_" + t].values for t in TERMS])[0]
        Fd = np.column_stack([dec["inter_" + t].values for t in TERMS])
        dF.append(Fd - Fn[None, :])
        owner += [code] * len(dec)
    return np.vstack(dF), np.array(owner)


def scale_of(d):
    sc = np.abs(d).std(axis=0)
    sc[sc == 0] = 1.0
    return sc


def augment(Z):
    return np.vstack([Z, -Z]), np.concatenate([np.ones(len(Z)),
                                               np.zeros(len(Z))])


def make_folds(codes, n_folds, seed):
    rng = np.random.default_rng(seed)
    c = np.array(sorted(codes))
    rng.shuffle(c)
    return [list(c[i::n_folds]) for i in range(n_folds)]


# ------------------------------------------------------ 1. second splits

def second_splits(dF, owner):
    sc = scale_of(dF)
    Z = dF / sc
    X, y = augment(Z)
    m = GradientBoostingClassifier(n_estimators=N_TREES, max_depth=TREE_DEPTH,
                                   learning_rate=LEARNING_RATE,
                                   min_samples_leaf=MIN_LEAF,
                                   random_state=SEED)
    m.fit(X, y)

    rows = []
    for k in range(100):
        t = m.estimators_[k, 0].tree_
        root_f = int(t.feature[0])
        if root_f < 0 or TERMS[root_f] != "hbond":
            continue
        lo, hi = int(t.children_left[0]), int(t.children_right[0])
        fl, fh = int(t.feature[lo]), int(t.feature[hi])
        rows.append({
            "tree": k + 1,
            "root_threshold_standardised": float(t.threshold[0]),
            "root_threshold_original_units": float(t.threshold[0] * sc[KH]),
            "low_side_second_split": TERMS[fl] if fl >= 0 else "leaf",
            "high_side_second_split": TERMS[fh] if fh >= 0 else "leaf",
        })
    E = pd.DataFrame(rows)

    boot_rows = []
    rng = np.random.default_rng(SEED)
    ucodes = np.array(sorted(set(owner)))
    for _ in range(N_BOOT):
        pick = rng.choice(ucodes, size=len(ucodes), replace=True)
        idx = np.concatenate([np.where(owner == c)[0] for c in pick])
        db = dF[idx]
        scb = scale_of(db)
        Xb, yb = augment(db / scb)
        tb = DecisionTreeClassifier(max_depth=2, min_samples_leaf=MIN_LEAF,
                                    random_state=SEED).fit(Xb, yb).tree_
        rf = int(tb.feature[0])
        if rf < 0 or TERMS[rf] != "hbond":
            continue
        lo, hi = int(tb.children_left[0]), int(tb.children_right[0])
        fl, fh = int(tb.feature[lo]), int(tb.feature[hi])
        boot_rows.append({
            "root_threshold_original_units": float(tb.threshold[0] * scb[KH]),
            "low_side_second_split": TERMS[fl] if fl >= 0 else "leaf",
            "high_side_second_split": TERMS[fh] if fh >= 0 else "leaf",
        })
    B = pd.DataFrame(boot_rows)
    return E, B, m, sc


# -------------------------------------------- 2. what the ensemble fixes

def ensemble_fixes(dF, owner, n_trees=100):
    folds = make_folds(set(owner), N_FOLDS, SEED)
    oof = np.zeros(len(dF))
    for fold in folds:
        te = np.isin(owner, fold)
        tr = ~te
        sc = scale_of(dF[tr])
        X, y = augment(dF[tr] / sc)
        mm = GradientBoostingClassifier(n_estimators=n_trees,
                                        max_depth=TREE_DEPTH,
                                        learning_rate=LEARNING_RATE,
                                        min_samples_leaf=MIN_LEAF,
                                        random_state=SEED).fit(X, y)
        oof[te] = mm.decision_function(dF[te] / sc)
    lin_ok = (dF @ W) > 0
    ens_ok = oof > 0

    s_full = dF @ W
    w0 = W.copy()
    w0[KR] = 0.0
    rep_wrong = (s_full <= 0) & ((dF @ w0) > 0)   # repulsion decisive-INCORRECT

    fixed = (~lin_ok) & ens_ok
    broke = lin_ok & (~ens_ok)
    return pd.DataFrame([{
        "n_trees": n_trees,
        "comparisons": int(len(dF)),
        "linear_wrong": int((~lin_ok).sum()),
        "ensemble_fixes": int(fixed.sum()),
        "fix_rate_of_linear_errors": float(fixed.sum() / (~lin_ok).sum()),
        "repulsion_wrong_way_total": int(rep_wrong.sum()),
        "fixed_that_were_repulsion_wrong_way": int((fixed & rep_wrong).sum()),
        "share_of_repulsion_wrong_way_fixed":
            float((fixed & rep_wrong).sum() / rep_wrong.sum()),
        "share_of_fixes_that_are_repulsion": 
            float((fixed & rep_wrong).sum() / max(fixed.sum(), 1)),
        "ensemble_newly_wrong": int(broke.sum()),
        "net_improvement": int(fixed.sum() - broke.sum()),
        "linear_accuracy": float(lin_ok.mean()),
        "ensemble_accuracy": float(ens_ok.mean()),
    }])


# ------------------------------------------ 3. context-dependent weights

def refit(d, own):
    """Logistic fit on antisymmetric data, no intercept; weights in original
    term units.  Accuracy is out-of-fold over complexes."""
    sc = scale_of(d)
    X, y = augment(d / sc)
    lr = LogisticRegression(fit_intercept=False, C=1e6, max_iter=5000)
    lr.fit(X, y)
    w = lr.coef_[0] / sc

    folds = make_folds(set(own), N_FOLDS, SEED)
    oof = np.zeros(len(d))
    for fold in folds:
        te = np.isin(own, fold)
        tr = ~te
        if te.sum() == 0 or tr.sum() == 0:
            continue
        s2 = scale_of(d[tr])
        Xt, yt = augment(d[tr] / s2)
        m2 = LogisticRegression(fit_intercept=False, C=1e6,
                                max_iter=5000).fit(Xt, yt)
        oof[te] = (d[te] / s2) @ m2.coef_[0]
    return w, float((oof > 0).mean())


def context_weights(dF, owner, thr_original):
    """Context must be a SYMMETRIC function of the comparison.

    The root threshold lands at essentially zero in original hbond units, so
    splitting on the SIGNED hbond difference splits the augmented data into
    its two label classes: every point's mirror falls on the other side, and
    a refit inside one side is trained against its own mirrored copies.  That
    produces near-perfect accuracy and an hbond weight that flips sign
    between the sides, neither of which means anything.

    |hbond difference| is invariant under the mirror, so a point and its
    negation stay in the same context.  That is the split used here: is the
    hydrogen-bonding difference between the two poses large or small?
    """
    mag = np.abs(dF[:, KH])
    cut = float(np.median(mag))
    lo = mag <= cut
    hi = ~lo
    rows = []
    for label, m in ((f"small |hbond difference| (<= {cut:.3f})", lo),
                     (f"large |hbond difference| (> {cut:.3f})", hi),
                     ("all comparisons", np.ones(len(dF), bool))):
        w, acc = refit(dF[m], owner[m])
        wn = w / np.linalg.norm(w)
        rec = {"subset": label, "n": int(m.sum()),
               "complexes": int(len(set(owner[m]))),
               "pairwise_acc_refit_oof": acc,
               "pairwise_acc_published": float(((dF[m] @ W) > 0).mean())}
        for k, t in enumerate(TERMS):
            rec["w_" + t] = float(w[k])
            rec["wnorm_" + t] = float(wn[k])
        rows.append(rec)
    Wn = W / np.linalg.norm(W)
    rec = {"subset": "published weights", "n": int(len(dF)),
           "complexes": int(len(set(owner))),
           "pairwise_acc_refit_oof": np.nan,
           "pairwise_acc_published": float(((dF @ W) > 0).mean())}
    for k, t in enumerate(TERMS):
        rec["w_" + t] = float(W[k])
        rec["wnorm_" + t] = float(Wn[k])
    rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_v2")
    args = ap.parse_args()
    out = RESULTS / f"set6_paper{args.suffix}_joint"
    out.mkdir(parents=True, exist_ok=True)

    dF, owner = build(args.suffix)
    say(f"{len(dF)} comparisons over {len(set(owner))} complexes\n")

    say("######## 1. SECOND SPLITS ########\n")
    E, B, model, sc = second_splits(dF, owner)
    say(f"ensemble: {len(E)} of the first 100 trees root on hbond")
    say("\n  low-hbond-difference side, second split:")
    say(E["low_side_second_split"].value_counts().to_string())
    say("\n  high-hbond-difference side, second split:")
    say(E["high_side_second_split"].value_counts().to_string())
    say(f"\n  trees whose two sides consult DIFFERENT terms: "
        f"{int((E.low_side_second_split != E.high_side_second_split).sum())}"
        f" / {len(E)}")
    say(f"\nbootstrap depth-2: {len(B)} of {N_BOOT} root on hbond")
    say("\n  low side:")
    say(B["low_side_second_split"].value_counts().to_string())
    say("\n  high side:")
    say(B["high_side_second_split"].value_counts().to_string())
    say(f"\n  different terms on the two sides: "
        f"{int((B.low_side_second_split != B.high_side_second_split).sum())}"
        f" / {len(B)}")
    thr = float(E["root_threshold_original_units"].iloc[0])
    say(f"\n  tree-1 root threshold, original hbond units: {thr:.4f}")
    say(f"  bootstrap median root threshold: "
        f"{B['root_threshold_original_units'].median():.4f}")

    say("\n######## 2. WHAT THE ENSEMBLE FIXES ########\n")
    F = ensemble_fixes(dF, owner, 100)
    say(F.T.to_string())

    say("\n######## 3. CONTEXT-DEPENDENT WEIGHTS ########\n")
    say("  NOTE: context is |hbond difference|, not the signed value -- see")
    say("  context_weights docstring.  The root threshold is ~0, so a signed")
    say("  split would separate the augmented data into its label classes.")
    say("")
    C = context_weights(dF, owner, thr)
    say(C[["subset", "n", "pairwise_acc_published", "pairwise_acc_refit_oof"]
          ].round(4).to_string(index=False))
    say("\nnormalised weights (unit L2), comparable across rows:")
    say(C[["subset"] + ["wnorm_" + t for t in TERMS]].round(4
        ).to_string(index=False))

    E.to_csv(out / "J1_second_splits_ensemble.csv", index=False)
    B.to_csv(out / "J1_second_splits_bootstrap.csv", index=False)
    F.to_csv(out / "J2_ensemble_fixes.csv", index=False)
    C.to_csv(out / "J3_context_weights.csv", index=False)
    say(f"\n-> {out}")


if __name__ == "__main__":
    main()
