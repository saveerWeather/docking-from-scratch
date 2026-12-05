"""Sections A, C, D, F, G of the paper's numbers, set 6 only.

The paper's Methods section is the oracle. Two things the existing analysis code
did differently from the paper are corrected here:

1. INTERMOLECULAR PAIRS ONLY. Table 1 says each term is "summed over every
   protein/ligand atom pair within 8 angstroms". scoring.feature_matrix defaults
   to use_intra=True and analysis.build_pairs takes that default, so every
   earlier number also carried intra-ligand pairs. Those are not in the paper's
   definition, so they are dropped.

2. PUBLISHED WEIGHTS AT FULL PRECISION. scoring.VINA_WEIGHTS holds the 3-4
   significant figures Table 1 DISPLAYS. The published weights have six decimal
   places, and rounding can flip a marginal decisive case, which the decisive
   set is built out of.

Everything else follows the Methods as written: decisive sets by zeroing one
weight with no refit anywhere, boosted trees on the five pairwise differences
with antisymmetric augmentation and standardisation, folds over complexes.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scoring
import analysis

ROOT = HERE.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "set6_paper"
SUFFIX = ""

TERMS = list(scoring.TERMS)

PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156,
             "repulsion": 0.840245, "hydrophobic": -0.035069,
             "hbond": -0.587439}
W = np.array([PUBLISHED[t] for t in TERMS])

SEED = 0
N_FOLDS = 5
LEARNING_RATE = 0.08
N_TREES = 600
TREE_DEPTH = 2
STAGES = [1, 2, 5, 10, 25, 50, 100, 200, 400, 600]
BLOCKS = [(0, 10), (10, 50), (50, 100), (100, 300), (300, 600)]
N_BOOT = 200
BOOT_DEPTH = 1
DECOY_MIN_RMSD = 2.0


def say(m=""):
    print(m, flush=True)


def subsample_fixed(df, k, seed=SEED):
    """Give every complex exactly k decoys, so rank-1 means one thing.

    Rank-1 asks whether the crystal pose beats EVERY decoy, so a complex with
    11 competitors is a much easier test than one with 107.  Complexes that
    cannot supply k decoys are dropped, and how many is reported.
    """
    rng = np.random.default_rng(seed)
    keep = []
    dropped = []
    for code, sub in df.groupby("code"):
        nat = sub[sub["pose_id"] == 0]
        dec = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= DECOY_MIN_RMSD)]
        if len(dec) < k or len(nat) == 0:
            dropped.append((code, len(dec)))
            continue
        pick = rng.choice(dec.index.values, size=k, replace=False)
        keep.append(pd.concat([nat, dec.loc[pick]]))
    say(f"  fixed decoy count {k}: kept {len(keep)} complexes, "
        f"dropped {len(dropped)} that could not supply it")
    sel = pd.concat(keep, ignore_index=True)[["code", "pose_id"]]
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "selected_poses.csv", index=False)
    for code, n in sorted(dropped, key=lambda x: x[1]):
        say(f"    dropped {code} (only {n} decoys)")
    return pd.concat(keep, ignore_index=True)


# ------------------------------------------------------------------ pairs

def build_pairs_inter_only(df, codes):
    """dF = F_decoy - F_native over INTERMOLECULAR terms only.

    Sign convention kept from analysis.build_pairs: ranking correctly means
    w . dF > 0, i.e. the decoy scores higher (worse) than the crystal pose.
    """
    dF, owner, pose_ids = [], [], []
    for code in codes:
        sub = df[df["code"] == code]
        nat = sub[sub["pose_id"] == 0].drop_duplicates("code")
        dec = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= DECOY_MIN_RMSD)]
        if len(nat) == 0 or len(dec) == 0:
            continue
        Fn = np.column_stack([nat["inter_" + t].values for t in TERMS])[0]
        Fd = np.column_stack([dec["inter_" + t].values for t in TERMS])
        dF.append(Fd - Fn[None, :])
        owner += [code] * len(dec)
        pose_ids += list(dec["pose_id"].values)
    return np.vstack(dF), np.array(owner), np.array(pose_ids)


# ------------------------------------------------------- A: set composition

def composition(df, codes):
    dec = df[df["pose_id"] != 0]
    per = dec.groupby("code").size()
    r = dec["rmsd"]
    rows = [
        ("complexes", len(codes)),
        ("total decoys", int(len(dec))),
        ("decoys per complex, median", float(per.median())),
        ("decoys per complex, IQR low (p25)", float(np.percentile(per, 25))),
        ("decoys per complex, IQR high (p75)", float(np.percentile(per, 75))),
        ("decoys per complex, min", int(per.min())),
        ("decoys per complex, max", int(per.max())),
        ("decoy RMSD p0", float(np.percentile(r, 0))),
        ("decoy RMSD p25", float(np.percentile(r, 25))),
        ("decoy RMSD p50", float(np.percentile(r, 50))),
        ("decoy RMSD p75", float(np.percentile(r, 75))),
        ("decoy RMSD p100", float(np.percentile(r, 100))),
        ("decoy RMSD mean", float(r.mean())),
        ("decoy RMSD sd", float(r.std())),
    ]
    stats = RESULTS / f"set6_build_stats{SUFFIX}.csv"
    if stats.exists():
        B = pd.read_csv(stats)
        rows += [
            ("candidates dumped by patched vina, total",
             int(B["candidates_dumped"].sum())),
            ("candidates dumped, median per complex",
             float(B["candidates_dumped"].median())),
            ("candidates dumped, min per complex",
             int(B["candidates_dumped"].min())),
            ("candidates dumped, max per complex",
             int(B["candidates_dumped"].max())),
            ("poses dropped for being within 2A of crystal",
             int(B["dropped_within_2A"].sum())),
        ]
    C = pd.DataFrame(rows, columns=["quantity", "value"])
    say(C.to_string(index=False))
    return C


# ------------------------------------------------------------- C: accuracy

def accuracy(dF, owner):
    s = dF @ W
    correct = s > 0
    per = pd.Series(correct).groupby(pd.Series(owner)).mean()
    allright = pd.Series(correct).groupby(pd.Series(owner)).all()
    rows = [
        ("complexes (denominator for rank-1)", float(len(per))),
        ("rank-1 accuracy", float(allright.mean())),
        ("rank-1 numerator (complexes whose crystal pose beats every decoy)",
         float(allright.sum())),
        ("decoy/crystal comparisons (denominator for pooled pairwise)",
         float(len(dF))),
        ("pairwise accuracy, complex-weighted", float(per.mean())),
        ("pairwise accuracy, pooled over comparisons", float(correct.mean())),
        ("pairwise numerator (comparisons ranked correctly)",
         float(correct.sum())),
    ]
    A = pd.DataFrame(rows, columns=["quantity", "value"])
    say(A.to_string(index=False))
    return A


# ------------------------------------------- D: weight versus decisiveness

def decisive(dF, owner, pose_ids):
    """Zero one weight, leave the other four published. No refit anywhere."""
    s_full = dF @ W
    rows, detail = [], []
    for k, term in enumerate(TERMS):
        w0 = W.copy()
        w0[k] = 0.0
        s_drop = dF @ w0
        dc = (s_full > 0) & (s_drop <= 0)
        di = (s_full <= 0) & (s_drop > 0)
        n_dec = int(dc.sum() + di.sum())
        rows.append({
            "term": term,
            "published_weight": PUBLISHED[term],
            "abs_published_weight": abs(PUBLISHED[term]),
            "decisive_total": n_dec,
            "decisive_correct": int(dc.sum()),
            "decisive_incorrect": int(di.sum()),
            "decisive_correct_rate_of_decisive":
                float(dc.sum() / n_dec) if n_dec else np.nan,
            "decisive_incorrect_rate_of_decisive":
                float(di.sum() / n_dec) if n_dec else np.nan,
            "decisive_correct_rate_of_all_comparisons":
                float(dc.sum() / len(dF)),
            "decisive_incorrect_rate_of_all_comparisons":
                float(di.sum() / len(dF)),
            "frac_of_comparisons_decisive": float(n_dec / len(dF)),
            "complexes_decisive_at_least_once":
                int(len(set(owner[dc | di]))),
        })
        for mask, kind in ((dc, "correct"), (di, "incorrect")):
            for i in np.where(mask)[0]:
                detail.append({"term": term, "kind": kind,
                               "code": owner[i],
                               "pose_id": int(pose_ids[i]),
                               "s_full": float(s_full[i]),
                               "s_zeroed": float(s_drop[i]),
                               **{"d_" + n: float(dF[i, j])
                                  for j, n in enumerate(TERMS)}})
    D = pd.DataFrame(rows)
    say(D.to_string(index=False))
    return D, pd.DataFrame(detail)


# ----------------------------------------------------------- F: boosting

def standardise(dFtr):
    scale = np.abs(dFtr).std(axis=0)
    scale[scale == 0] = 1.0
    return scale


def boosting(dF, owner, folds):
    from sklearn.ensemble import GradientBoostingClassifier

    oof = {n: np.zeros(len(dF)) for n in STAGES}
    for fold in folds:
        te = np.isin(owner, fold)
        tr = ~te
        if te.sum() == 0 or tr.sum() == 0:
            continue
        scale = standardise(dF[tr])
        Ztr, Zte = dF[tr] / scale, dF[te] / scale
        X = np.vstack([Ztr, -Ztr])
        y = np.concatenate([np.ones(len(Ztr)), np.zeros(len(Ztr))])
        m = GradientBoostingClassifier(n_estimators=N_TREES,
                                       max_depth=TREE_DEPTH,
                                       learning_rate=LEARNING_RATE,
                                       min_samples_leaf=50,
                                       random_state=SEED)
        m.fit(X, y)
        want = set(STAGES)
        for i, sc in enumerate(m.staged_decision_function(Zte), start=1):
            if i in want:
                oof[i][te] = sc.ravel()

    s_lin = dF @ W
    lin_pair = float(pd.Series(s_lin > 0).groupby(
        pd.Series(owner)).mean().mean())
    lin_r1 = float(pd.Series(s_lin > 0).groupby(
        pd.Series(owner)).all().mean())

    rows = []
    for n in STAGES:
        c = oof[n] > 0
        rows.append({
            "n_trees": n,
            "pairwise_acc": float(pd.Series(c).groupby(
                pd.Series(owner)).mean().mean()),
            "rank1": float(pd.Series(c).groupby(
                pd.Series(owner)).all().mean()),
            "linear_pairwise_acc": lin_pair,
            "linear_rank1": lin_r1,
        })
        say(f"    {n:4d} trees   pair {rows[-1]['pairwise_acc']:.4f}   "
            f"rank-1 {rows[-1]['rank1']:.4f}   "
            f"(linear {lin_pair:.4f} / {lin_r1:.4f})")
    C = pd.DataFrame(rows)

    first_pair = C[C["pairwise_acc"] > lin_pair]["n_trees"]
    first_r1 = C[C["rank1"] > lin_r1]["n_trees"]
    X = pd.DataFrame([{
        "first_n_trees_pairwise_exceeds_linear":
            int(first_pair.iloc[0]) if len(first_pair) else -1,
        "first_n_trees_rank1_exceeds_linear":
            int(first_r1.iloc[0]) if len(first_r1) else -1,
        "linear_pairwise_acc": lin_pair,
        "linear_rank1": lin_r1,
        "best_pairwise_acc": float(C["pairwise_acc"].max()),
        "best_rank1": float(C["rank1"].max()),
    }])
    say()
    say(X.to_string(index=False))
    return C, X


def root_blocks(dF):
    from sklearn.ensemble import GradientBoostingClassifier

    scale = standardise(dF)
    Z = dF / scale
    X = np.vstack([Z, -Z])
    y = np.concatenate([np.ones(len(Z)), np.zeros(len(Z))])
    m = GradientBoostingClassifier(n_estimators=N_TREES, max_depth=TREE_DEPTH,
                                   learning_rate=LEARNING_RATE,
                                   min_samples_leaf=50, random_state=SEED)
    m.fit(X, y)
    roots = []
    for k in range(N_TREES):
        f = int(m.estimators_[k, 0].tree_.feature[0])
        roots.append(TERMS[f] if f >= 0 else "leaf")

    say("    first 25 roots: "
        + " ".join(f"{i+1}:{r}" for i, r in enumerate(roots[:25])))
    rep = [i + 1 for i, r in enumerate(roots) if r == "repulsion"]
    say(f"    repulsion takes a root split {len(rep)} times out of {N_TREES}"
        + (f"; first at tree {rep[0]}" if rep else "; never"))

    rows = []
    for lo, hi in BLOCKS:
        vc = pd.Series(roots[lo:hi]).value_counts(normalize=True)
        row = {"trees": f"{lo+1}-{hi}"}
        for t in TERMS:
            row[t] = float(vc.get(t, 0.0))
        rows.append(row)
    B = pd.DataFrame(rows)
    say(B.round(3).to_string(index=False))

    R = pd.DataFrame([{
        "repulsion_root_count": len(rep),
        "n_trees": N_TREES,
        "repulsion_first_root_tree_index": rep[0] if rep else -1,
        "root_sequence_first_25": " ".join(roots[:25])}])
    return B, R, roots


def boot_root(dF, owner):
    from sklearn.tree import DecisionTreeClassifier

    scale = standardise(dF)
    Z = dF / scale
    rng = np.random.default_rng(SEED)
    ucodes = np.array(sorted(set(owner)))
    roots = []
    for _ in range(N_BOOT):
        pick = rng.choice(ucodes, size=len(ucodes), replace=True)
        sel = np.concatenate([np.where(owner == c)[0] for c in pick])
        Zb = Z[sel]
        Xb = np.vstack([Zb, -Zb])
        yb = np.concatenate([np.ones(len(Zb)), np.zeros(len(Zb))])
        m = DecisionTreeClassifier(max_depth=BOOT_DEPTH, min_samples_leaf=50,
                                   random_state=SEED)
        m.fit(Xb, yb)
        roots.append(TERMS[int(m.tree_.feature[0])])
    vc = pd.Series(roots).value_counts(normalize=True)
    S = pd.DataFrame([{"term": t,
                       "root_share_depth1_200boot": float(vc.get(t, 0.0)),
                       "root_count_depth1_200boot":
                           int((pd.Series(roots) == t).sum()),
                       "n_bootstraps": N_BOOT} for t in TERMS])
    say(S.to_string(index=False))
    return S


# ------------------------------------------------- G: crystal pose diagnostic

def crystal_diagnostic(df, dF, owner):
    rows = []
    for k, t in enumerate(TERMS):
        d = dF[:, k]
        rows.append({
            "term": t,
            "published_weight": PUBLISHED[t],
            "mean_decoy_minus_crystal": float(d.mean()),
            "median_decoy_minus_crystal": float(np.median(d)),
            # The term favours the crystal pose when its WEIGHTED contribution
            # to the margin is positive, i.e. w*d > 0.  For the four negative
            # weights that means d < 0 (the decoy has less of the term); for
            # repulsion, the only positive weight, it means d > 0.  Testing
            # d > 0 directly would invert four rows out of five.
            "frac_comparisons_term_favours_crystal":
                float((PUBLISHED[t] * d > 0).mean()),
            "mean_weighted_contribution_to_margin":
                float((PUBLISHED[t] * d).mean()),
            "n_comparisons": int(len(d)),
        })
    M = pd.DataFrame(rows)
    say(M.to_string(index=False))

    nat = df[df["pose_id"] == 0]
    dec = df[df["pose_id"] != 0]
    rows = []
    for label, sub in (("crystal poses", nat), ("decoys", dec)):
        v = sub["inter_repulsion"]
        rows.append({
            "pose_set": label,
            "n": int(len(v)),
            "frac_nonzero_repulsion": float((v > 0).mean()),
            "median_repulsion": float(v.median()),
            "p90_repulsion": float(np.percentile(v, 90)),
            "mean_repulsion": float(v.mean()),
            "max_repulsion": float(v.max()),
        })
    R = pd.DataFrame(rows)
    say()
    say(R.to_string(index=False))
    return M, R


# --------------------------------------------------------------------- main

def main():
    global SUFFIX, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    ap.add_argument("--fixed-decoys", type=int, default=0,
                    help="subsample every complex to exactly this many decoys, "
                         "dropping complexes that cannot supply them; 0 = off")
    args = ap.parse_args()
    SUFFIX = args.suffix
    OUT = RESULTS / f"set6_paper{args.suffix}"
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS / f"pose_dataset_set6{args.suffix}.csv")
    if args.fixed_decoys:
        df = subsample_fixed(df, args.fixed_decoys)
    codes = sorted(df["code"].unique())

    say("######## A. SET COMPOSITION ########")
    say()
    C = composition(df, codes)
    say()

    dF, owner, pids = build_pairs_inter_only(df, codes)
    say(f"  pairs built from INTERMOLECULAR terms only: {dF.shape}")
    say()

    say("######## C. ACCURACY, PUBLISHED WEIGHTS ########")
    say()
    AC = accuracy(dF, owner)
    say()

    say("######## D. WEIGHT VERSUS DECISIVENESS ########")
    say()
    D, Ddet = decisive(dF, owner, pids)
    say()

    say("######## F. BOOSTING ########")
    say()
    folds = scoring.make_folds(codes, n_folds=N_FOLDS, seed=SEED)
    CV, FX = boosting(dF, owner, folds)
    say()
    say("  ROOT SPLIT BY BLOCK")
    B, RR, _ = root_blocks(dF)
    say()
    say(f"  SINGLE-TREE ROOT, DEPTH {BOOT_DEPTH}, {N_BOOT} BOOTSTRAPS")
    S = boot_root(dF, owner)
    say()

    say("######## G. CRYSTAL POSE DIAGNOSTIC ########")
    say()
    M, RP = crystal_diagnostic(df, dF, owner)
    say()

    # Table D needs the bootstrap root share joined on, per the brief.
    D = D.merge(S[["term", "root_share_depth1_200boot"]], on="term")
    D.to_csv(OUT / "D_weight_vs_decisive.csv", index=False)
    Ddet.to_csv(OUT / "D_decisive_cases.csv", index=False)
    C.to_csv(OUT / "A_composition.csv", index=False)
    AC.to_csv(OUT / "C_accuracy.csv", index=False)
    CV.to_csv(OUT / "F_boosting_curve.csv", index=False)
    FX.to_csv(OUT / "F_boosting_crossover.csv", index=False)
    B.to_csv(OUT / "F_root_by_block.csv", index=False)
    RR.to_csv(OUT / "F_repulsion_roots.csv", index=False)
    S.to_csv(OUT / "F_root_bootstraps.csv", index=False)
    M.to_csv(OUT / "G_per_term_margin.csv", index=False)
    RP.to_csv(OUT / "G_repulsion_crystal_vs_decoy.csv", index=False)

    say(f"-> {OUT}")


if __name__ == "__main__":
    main()
