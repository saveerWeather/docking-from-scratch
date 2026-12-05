"""Section H: WHEN is each term decisive, and when it is wrong, why?

Section D reports how often each term is decisive and how often it is right.
That is a rate, and a rate on its own explains nothing.  This script
characterises the decisive set itself.

Two questions per term.

1. WHEN IS THE TERM DECISIVE?  A term is decisive for a comparison when
   zeroing its weight flips the verdict, which happens only when two things
   coincide: the other four terms leave the comparison nearly tied, and this
   term's own weighted difference is large enough to break the tie.  Both are
   measured directly -- the residual margin without the term, and the term's
   own weighted contribution -- inside the decisive set and over all
   comparisons, so the two can be compared.

2. WHEN IT IS DECISIVE AND WRONG, WHAT IS DIFFERENT?  For terms with a real
   failure rate the decisive-correct and decisive-incorrect cases are split
   apart and compared on: the raw decoy-minus-crystal difference of the term,
   the decoy's RMSD from the crystal pose, the crystal pose's own absolute
   value of the term, and how thin the residual margin was.  Whether the
   failures concentrate in a few complexes or spread over many is also
   reported, because a failure mode localised to three complexes is a
   different claim from one spread over forty.

Pairs are rebuilt from the SAME selected poses as section D, read from that
section's selected_poses.csv, so the comparison set is identical by
construction rather than by matching parameters.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]

PUBLISHED = {"gauss1": -0.035579, "gauss2": -0.005156,
             "repulsion": 0.840245, "hydrophobic": -0.035069,
             "hbond": -0.587439}
W = np.array([PUBLISHED[t] for t in TERMS])

DECOY_MIN_RMSD = 2.0


def say(m=""):
    print(m, flush=True)


def build_pairs(df, codes):
    """dF = F_decoy - F_crystal over intermolecular terms only.

    Also carried out: the decoy's RMSD and the crystal pose's own absolute
    term values, both needed to characterise the decisive set.
    """
    dF, owner, pose_ids, rmsds, Fcryst = [], [], [], [], []
    for code in codes:
        sub = df[df["code"] == code]
        nat = sub[sub["pose_id"] == 0].drop_duplicates("code")
        dec = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= DECOY_MIN_RMSD)]
        if len(nat) == 0 or len(dec) == 0:
            continue
        Fn = np.column_stack([nat["inter_" + t].values for t in TERMS])[0]
        Fd = np.column_stack([dec["inter_" + t].values for t in TERMS])
        dF.append(Fd - Fn[None, :])
        Fcryst.append(np.repeat(Fn[None, :], len(dec), axis=0))
        owner += [code] * len(dec)
        pose_ids += list(dec["pose_id"].values)
        rmsds += list(dec["rmsd"].values)
    return (np.vstack(dF), np.array(owner), np.array(pose_ids),
            np.array(rmsds), np.vstack(Fcryst))


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def characterise(dF, owner, pose_ids, rmsds, Fcryst):
    s_full = dF @ W
    n_all = len(dF)

    mech, split, cases = [], [], []

    for k, term in enumerate(TERMS):
        w0 = W.copy()
        w0[k] = 0.0
        s_zeroed = dF @ w0

        # same definition as section D, verbatim
        dc = (s_full > 0) & (s_zeroed <= 0)
        di = (s_full <= 0) & (s_zeroed > 0)
        dec = dc | di

        own = PUBLISHED[term] * dF[:, k]      # this term's weighted contribution

        # ----------------------------------------- 1. when is it decisive?
        mech.append({
            "term": term,
            "published_weight": PUBLISHED[term],
            "n_decisive": int(dec.sum()),
            "frac_decisive": float(dec.sum() / n_all),
            # the margin left by the OTHER FOUR terms
            "median_abs_residual_margin_decisive": med(np.abs(s_zeroed[dec])),
            "median_abs_residual_margin_all": med(np.abs(s_zeroed)),
            # this term's OWN weighted contribution
            "median_abs_own_contribution_decisive": med(np.abs(own[dec])),
            "median_abs_own_contribution_all": med(np.abs(own)),
            # how near-tied the full comparison was
            "median_abs_full_margin_decisive": med(np.abs(s_full[dec])),
            "median_abs_full_margin_all": med(np.abs(s_full)),
            "median_decoy_rmsd_decisive": med(rmsds[dec]),
            "median_decoy_rmsd_all": med(rmsds),
        })

        # --------------------------- 2. correct versus incorrect, when decisive
        row = {"term": term,
               "n_correct": int(dc.sum()),
               "n_incorrect": int(di.sum()),
               "correct_rate": float(dc.sum() / dec.sum()) if dec.sum() else np.nan}
        for label, m in (("correct", dc), ("incorrect", di)):
            row[f"median_d_term_{label}"] = med(dF[m, k])
            row[f"median_crystal_own_value_{label}"] = med(Fcryst[m, k])
            row[f"median_decoy_own_value_{label}"] = med(Fcryst[m, k] + dF[m, k])
            row[f"median_decoy_rmsd_{label}"] = med(rmsds[m])
            row[f"median_abs_residual_margin_{label}"] = med(np.abs(s_zeroed[m]))
            row[f"n_complexes_{label}"] = int(len(set(owner[m])))
        # does the failure concentrate, or spread?
        if di.sum():
            per = pd.Series(owner[di]).value_counts()
            row["incorrect_top_complex"] = str(per.index[0])
            row["incorrect_top_complex_share"] = float(per.iloc[0] / di.sum())
            row["incorrect_complexes_covering_half"] = int(
                (per.cumsum() / di.sum() <= 0.5).sum() + 1)
        split.append(row)

        for m, kind in ((dc, "correct"), (di, "incorrect")):
            for i in np.where(m)[0]:
                cases.append({
                    "term": term, "kind": kind, "code": owner[i],
                    "pose_id": int(pose_ids[i]), "decoy_rmsd": float(rmsds[i]),
                    "s_full": float(s_full[i]), "s_zeroed": float(s_zeroed[i]),
                    "own_weighted_contribution": float(own[i]),
                    **{"d_" + n: float(dF[i, j]) for j, n in enumerate(TERMS)},
                    **{"crystal_" + n: float(Fcryst[i, j])
                       for j, n in enumerate(TERMS)},
                })

    return pd.DataFrame(mech), pd.DataFrame(split), pd.DataFrame(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_v2")
    args = ap.parse_args()

    src = RESULTS / f"set6_paper{args.suffix}"
    out = RESULTS / f"set6_paper{args.suffix}_character"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RESULTS / f"pose_dataset_set6{args.suffix}.csv")

    sel = pd.read_csv(src / "selected_poses.csv")
    before = len(df)
    df = df.merge(sel, on=["code", "pose_id"], how="inner")
    say(f"restricted to section D's selected poses: {before} -> {len(df)} rows")

    codes = sorted(df["code"].unique())
    dF, owner, pids, rmsds, Fc = build_pairs(df, codes)
    say(f"comparisons: {len(dF)} over {len(set(owner))} complexes")
    say()

    mech, split, cases = characterise(dF, owner, pids, rmsds, Fc)

    say("######## WHEN IS EACH TERM DECISIVE ########")
    say()
    say(mech[["term", "n_decisive",
              "median_abs_residual_margin_decisive",
              "median_abs_residual_margin_all",
              "median_abs_own_contribution_decisive",
              "median_abs_own_contribution_all",
              "median_decoy_rmsd_decisive",
              "median_decoy_rmsd_all"]].round(4).to_string(index=False))
    say()
    say("######## DECISIVE-CORRECT VERSUS DECISIVE-INCORRECT ########")
    say()
    say(split[["term", "n_correct", "n_incorrect", "correct_rate",
               "median_d_term_correct", "median_d_term_incorrect",
               "median_crystal_own_value_correct",
               "median_crystal_own_value_incorrect",
               "median_decoy_rmsd_correct", "median_decoy_rmsd_incorrect",
               "n_complexes_incorrect"]].round(4).to_string(index=False))
    say()
    say(split[["term", "incorrect_top_complex", "incorrect_top_complex_share",
               "incorrect_complexes_covering_half"]].to_string(index=False))

    mech.to_csv(out / "H_when_decisive.csv", index=False)
    split.to_csv(out / "H_correct_vs_incorrect.csv", index=False)
    cases.to_csv(out / "H_decisive_cases_annotated.csv", index=False)
    say()
    say(f"-> {out}")


if __name__ == "__main__":
    main()
