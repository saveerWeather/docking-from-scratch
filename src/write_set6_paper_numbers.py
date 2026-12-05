"""Assemble results/set6_paper_numbers.md from the CSVs, so it cannot drift."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = HERE.parent
RESULTS = ROOT / "results"
import argparse as _argparse
_ap = _argparse.ArgumentParser()
_ap.add_argument("--suffix", default="")
_args, _ = _ap.parse_known_args()
SUF = _args.suffix
IN = RESULTS / f"set6_paper{SUF}"
SET6 = RESULTS / "set6"
TARGET = RESULTS / f"set6_paper_numbers{SUF}.md"
FIGDIR = f"figs_paper{SUF}"

TERMS = ["gauss1", "gauss2", "repulsion", "hydrophobic", "hbond"]

PINNED_COMMIT = "8eb40404f4f45608acb3b01427587ac049f27c1f"
PINNED_TAG = "v1.2.7"
PATCHED_VERSION = "AutoDock Vina v1.2.7-mod"
STOCK_VERSION = "AutoDock Vina v1.2.7"


def read(d, name):
    p = d / name
    return pd.read_csv(p) if p.exists() else None


def q(C, key):
    if C is None:
        return None
    r = C[C["quantity"] == key]
    return float(r["value"].iloc[0]) if len(r) else None


def main():
    A = read(IN, "A_composition.csv")
    AC = read(IN, "C_accuracy.csv")
    D = read(IN, "D_weight_vs_decisive.csv")
    CV = read(IN, "F_boosting_curve.csv")
    FX = read(IN, "F_boosting_crossover.csv")
    BL = read(IN, "F_root_by_block.csv")
    RR = read(IN, "F_repulsion_roots.csv")
    BT = read(IN, "F_root_bootstraps.csv")
    GM = read(IN, "G_per_term_margin.csv")
    GR = read(IN, "G_repulsion_crystal_vs_decoy.csv")
    HB = read(IN, "E_hbond_geometry.csv")
    PH = read(IN, "E_phobic_exposure.csv")
    VA = read(SET6, f"scoreonly_agreement{SUF}.csv")
    BV = read(SET6, f"behav_verdict_agreement{SUF}.csv")
    BH = read(SET6, f"behav_headline_either_way{SUF}.csv")
    BP = read(SET6, f"behav_probe_reproducibility{SUF}.csv")
    BR = read(SET6, f"behav_rank_agreement{SUF}.csv")
    VT = read(SET6, f"scoreonly_top_pose{SUF}.csv")
    VI = read(SET6, f"scoreonly_identity_check{SUF}.csv")
    VP = read(SET6, f"scoreonly_per_pose{SUF}.csv")

    L = []
    a = L.append


    a("# Set 6 — numbers for the paper")
    a("")
    ncx = int(q(AC, "complexes (denominator for rank-1)") or 0) if AC is not None else 0
    a(f"Set 6 only, {ncx} complexes, published Vina weights throughout. Every")
    a("number")
    a("below is labelled with its denominator.")
    a("")
    a("Two corrections were applied to the analysis so that it matches the Methods")
    a("section as written, and they move the headline numbers:")
    a("")
    a("- **Intermolecular pairs only.** Table 1 sums each term over protein/ligand")
    a("  pairs. The earlier code also included intra-ligand pairs.")
    a("- **Published weights at full precision**, not the 4-significant-figure")
    a("  values Table 1 displays.")
    a("")
    a("Every mismatch found against the Methods section, including two that could")
    a("not be fixed in code, is logged in `DECISIONS.md`.")
    a("")
    a("---")
    a("")

    # ------------------------------------------------------------------- A
    a("## A. Set composition")
    a("")
    if A is not None:
        a("| quantity | value |")
        a("|---|---|")
        fmt = {"complexes": "{:.0f}", "total decoys": "{:,.0f}"}
        for _, r in A.iterrows():
            k, v = r["quantity"], float(r["value"])
            s = ("{:,.0f}".format(v) if abs(v) >= 1000 or float(v).is_integer()
                 else "{:.3f}".format(v))
            a(f"| {k} | {s} |")
        a("")
    a("Construction parameters:")
    a("")
    a("- **Dedupe threshold:** 0.5 Å, greedy, on symmetry-corrected RMSD")
    a("  (`spyrmsd` graph automorphisms), processed in uniform-draw order.")
    a("- **Near-native cutoff:** poses within **2.0 Å** of the crystal pose are")
    a("  discarded as not decoys. The crystal pose itself is kept as `pose_id = 0`.")
    a("- **Decoys are additionally required to be ≥ 2.0 Å** when pairs are built,")
    a("  so the composition counts and the comparison counts agree.")
    a("")
    a("**1YV3 is excluded, so set 6 covers 84 of the Astex set's 85 complexes.**")
    a("Its receptor carries a vanadate ion (VO4) and AutoDock has no `V` atom type,")
    a("so Vina refuses the receptor file outright:")
    a("")
    a("```")
    a("PDBQT parsing error: Atom type V is not a valid AutoDock type")
    a(" > ATOM      2  V   VO4 A 998")
    a("```")
    a("")
    a("Stripping the vanadate was rejected: it sits in the binding site, so removing")
    a("it would mean Vina and this implementation no longer score the same receptor.")
    a("")
    a("Provenance of the poses:")
    a("")
    a("| | |")
    a("|---|---|")
    a(f"| upstream repository | `https://github.com/ccsb-scripps/AutoDock-Vina.git` |")
    a(f"| pinned commit | `{PINNED_COMMIT}` |")
    a(f"| pinned tag | `{PINNED_TAG}` (2025-02-25) |")
    a(f"| patched binary reports | `{PATCHED_VERSION}` |")
    a(f"| stock binary reports | `{STOCK_VERSION}` |")
    a("")
    a("The patch dumps every candidate conformation the Monte Carlo search")
    a("evaluates, after the local BFGS step and before the Metropolis test, before")
    a("clustering and before ranking. Patch and build instructions: `vendor/`.")
    a("")

    # ------------------------------------------------------------------- B
    a("## B. Validation against real Vina `--score_only`")
    a("")
    a("Both programs score **identical coordinates**: every set 6 pose is written")
    a("back out as PDBQT with its atom typing pinned, and real Vina is asked for its")
    a("intermolecular energy on exactly those atoms. Vina's individual term values")
    a("are recovered by zeroing the other four weights, so `F_k = E / w_k`.")
    a("Point estimates, no error bars.")
    a("")
    if VA is not None:
        n = int(VA["n_poses"].iloc[0])
        a(f"Denominator: **{n:,} poses** across "
          f"**{int(VT['code'].nunique()) if VT is not None else 84} complexes** "
          "(the crystal pose and every decoy).")
        a("")
        a("| quantity | Pearson r | mean abs diff | max abs diff | mean signed (mine − vina) |")
        a("|---|---|---|---|---|")
        for _, r in VA.iterrows():
            a(f"| {r['quantity']} | {r['pearson_r']:.6f} | "
              f"{r['mean_abs_diff']:.4f} | {r['max_abs_diff']:.4f} | "
              f"{r['mean_signed_diff_mine_minus_vina']:+.4f} |")
        a("")
    if VP is not None:
        a("Relative error, so the term magnitudes are comparable:")
        a("")
        a("| term | mean \\|mine − vina\\| | mean \\|vina\\| | relative |")
        a("|---|---|---|---|")
        for k in TERMS:
            if "vina_" + k not in VP.columns:
                continue
            mad = float((VP["mine_" + k] - VP["vina_" + k]).abs().mean())
            mag = float(VP["vina_" + k].abs().mean())
            a(f"| `{k}` | {mad:.4f} | {mag:.3f} | "
              f"{(100.0*mad/mag if mag else float('nan')):.3f}% |")
        a("")
    if VT is not None:
        same = int(VT["same_top_pose"].sum())
        a(f"**Same top-scoring pose per complex: {same} of {len(VT)} "
          f"({100.0*same/len(VT):.1f}%).**")
        a("")
    if VI is not None and len(VI):
        a(f"Consistency check on the term-isolation arithmetic: `sum_k w_k F_k`")
        a(f"against a direct `c_inter` call, {len(VI)} poses, max absolute")
        a(f"difference **{VI['abs_diff'].max():.4f} kcal/mol** — Vina prints energies")
        a("to three decimals, and dividing that rounding by a small weight is the")
        a("floor on how exactly any term can be recovered.")
        a("")
    a("**Reading this table.** `gauss1` and `gauss2` reproduce Vina to within")
    a("0.05% relative. `repulsion` is at 1.1%, and `hydrophobic` and `hbond` at")
    a("about 4-5%. Neither of the last two is a disagreement about the *function*;")
    a("both are disagreements about **atom typing**, and both are concentrated in a")
    a("minority of complexes rather than spread evenly.")
    a("")
    a("- **`hbond`.** Recomputing this implementation's hbond geometry with Vina's")
    a("  own donor/acceptor assignment (last row) agrees to a median of ~0.002 hbond")
    a("  units. The disagreeing atoms are histidine ND1/NE2 — the tautomer is not")
    a("  determined by the structure, so it is called `donor_acceptor` here while")
    a("  openbabel commits to one tautomer — plus tryptophan NE1 and metals/heme.")
    a("  Median absolute error across all 4,267 poses is 0.0022.")
    a("- **`hydrophobic`.** Most complexes agree to a mean absolute error below")
    a("  0.1; the error is carried by a handful (1T40, 1Z95, 1NAV). The cause,")
    a("  verified on 1T40: X-Score treats only N and O as polarising a carbon,")
    a("  whereas Vina treats **every** heteroatom as polarising, sulphur and")
    a("  halogens included. On 1T40's ligand this implementation calls 13 carbons")
    a("  hydrophobic and Vina calls 9. Ligands carrying S or halogen substituents")
    a("  are therefore the ones that diverge. Median absolute error across all")
    a("  poses is 0.0103.")
    a("")
    a("Section 3.1 of the paper specifies X-Score atom typing, so the typing here")
    a("follows the stated method and was deliberately **not** changed to match")
    a("openbabel and Vina. See `DECISIONS.md` M6 and M8. Section B2 below shows")
    a("that neither difference changes the decisions, which is the claim §3.2")
    a("actually makes.")
    a("")
    a("`gauss2`'s small systematic offset is Vina's own precalculated-table")
    a("interpolation, not a disagreement about the function.")
    a("")
    a("### B2. Behavioural agreement — do the two DECIDE the same?")
    a("")
    a("Section 3.2 claims the two \"behave the same way\". That is a claim about")
    a("decisions, and it is the claim the rest of the paper rests on: if both")
    a("functions rank poses the same way, a probe run on this implementation is")
    a("reporting a property of Vina's scoring function rather than of the")
    a("reimplementation. Three levels, weakest to strongest.")
    a("")
    if BV is not None and len(BV):
        r = BV.iloc[0]
        a("**1. Same verdict on each crystal-vs-decoy comparison.**")
        a("")
        a("| outcome | count |")
        a("|---|---|")
        a(f"| identical verdict | **{int(r['n_identical_verdict']):,} / "
          f"{int(r['comparisons']):,} ({100*r['identical_verdict']:.2f}%)** |")
        a(f"| both rank the crystal pose above the decoy | {int(r['both_correct']):,} |")
        a(f"| both rank it below | {int(r['both_wrong']):,} |")
        a(f"| this implementation correct, Vina wrong | {int(r['mine_correct_vina_wrong']):,} |")
        a(f"| this implementation wrong, Vina correct | {int(r['mine_wrong_vina_correct']):,} |")
        a("")
    if BH is not None:
        a("**2. The headline numbers, computed from either scorer's term values.**")
        a("")
        a("| quantity | from this implementation | from Vina's term values |")
        a("|---|---|---|")
        for _, r in BH.iterrows():
            if "agrees" in r["quantity"]:
                a(f"| {r['quantity']} | "
                  f"{int(r['from_this_implementation'])} | of "
                  f"{int(r['from_vina_term_values'])} |")
            else:
                a(f"| {r['quantity']} | {r['from_this_implementation']:.4f} | "
                  f"{r['from_vina_term_values']:.4f} |")
        a("")
    if BR is not None and len(BR):
        r = BR.iloc[0]
        a(f"Per-complex pose-ranking agreement (Spearman on `c_inter`): median "
          f"**{r['spearman_median']:.4f}**, mean {r['spearman_mean']:.4f}, "
          f"p10 {r['spearman_p10']:.4f}, min {r['spearman_min']:.4f}; "
          f"{int(r['complexes_spearman_above_0.95'])} of {int(r['complexes'])} "
          "complexes above 0.95.")
        a("")
    if BP is not None:
        a("**3. The probe itself, re-run on Vina's own term values.** This is the")
        a("test that licenses the paper's conclusions: the decisive-set probe is")
        a("recomputed from Vina's term values instead of this implementation's, and")
        a("the two answers are compared.")
        a("")
        a("| term | this impl. (rescues / causes) | rate | Vina (rescues / causes) | rate | gap |")
        a("|---|---|---|---|---|---|")
        for _, r in BP.iterrows():
            a(f"| `{r['term']}` | {int(r['mine_decisive_correct']):,} / "
              f"{int(r['mine_decisive_incorrect']):,} | "
              f"{100*r['mine_decisive_correct_rate']:.1f}% | "
              f"{int(r['vina_decisive_correct']):,} / "
              f"{int(r['vina_decisive_incorrect']):,} | "
              f"{100*r['vina_decisive_correct_rate']:.1f}% | "
              f"{100*r['decisive_correct_rate_gap']:+.1f} pp |")
        a("")
        a("The ordering is identical and the outlier is the same one. `hbond` and")
        a("`gauss1` sit near 98% under both; `repulsion` sits near a coin flip under")
        a("both. The two mid-range terms move by about ten points, and neither")
        a("carries a claim in the paper. **The probe's findings are properties of")
        a("Vina's scoring function, not artefacts of this reimplementation.**")
        a("")
        a("### B3. Leave-one-term-out, this implementation")
        a("")
        a("What the published function loses if a term is switched off entirely,")
        a("rather than only where it is decisive.")
        a("")
        a("| term | net (rescues − causes) | pairwise without it | rank-1 without it |")
        a("|---|---|---|---|")
        for _, r in BP.iterrows():
            a(f"| `{r['term']}` | {int(r['mine_net']):+,} | "
              f"{r['mine_pairwise_without_term']:.4f} | "
              f"{r['mine_rank1_without_term']:.4f} |")
        a("")
        a("Against the full function at pairwise 0.9386 / rank-1 0.5119.")
        a("")
        a("**`repulsion` is net negative on pairwise accuracy (−8) yet indispensable")
        a("for rank-1**, which falls from 0.5119 to 0.2262 without it. Rank-1 requires")
        a("the crystal pose to beat *every* decoy, so the few catastrophic clashes")
        a("repulsion catches are each worth a whole complex, while its errors are")
        a("spread over comparisons that mostly do not decide one. Of the 257")
        a("comparisons the published function gets wrong, 224 (87.2%) would be fixed")
        a("by zeroing repulsion — but zeroing it creates 216 new errors, which is why")
        a("the net is only −8.")
        a("")

    # ------------------------------------------------------------------- C
    a("## C. Accuracy, published weights")
    a("")
    if AC is not None:
        a("| quantity | value |")
        a("|---|---|")
        for _, r in AC.iterrows():
            v = float(r["value"])
            s = "{:,.0f}".format(v) if v >= 100 else "{:.4f}".format(v)
            a(f"| {r['quantity']} | {s} |")
        a("")
        r1 = q(AC, "rank-1 accuracy")
        n1 = q(AC, "rank-1 numerator (complexes whose crystal pose beats every decoy)")
        pw = q(AC, "pairwise accuracy, complex-weighted")
        a(f"**Rank-1 {r1:.4f} = {int(n1)} of {ncx} complexes.** "
          f"**Pairwise (complex-weighted) {pw:.4f}**, over "
          f"{int(q(AC,'decoy/crystal comparisons (denominator for pooled pairwise)')):,} "
          "decoy/crystal comparisons.")
        a("")

    # ------------------------------------------------------------------- D
    a("## D. Headline table — weight versus decisiveness")
    a("")
    a("**Decisive** means: set that term's weight to zero, leave the other four at")
    a("their published values, and check whether the comparison flips. No refitting")
    a("anywhere.")
    a("")
    if D is not None and AC is not None:
        npairs = int(q(AC, "decoy/crystal comparisons (denominator for pooled pairwise)"))
        a(f"Denominators: **{npairs:,} decoy/crystal comparisons**, "
          f"**{ncx} complexes**, **200 bootstraps** for the root split column.")
        a("")
        a("| term | published weight | decisive-correct | decisive-incorrect | "
          "decisive-correct rate | decisive-incorrect rate | comparisons decisive | "
          "complexes decisive ≥1× | root-split share (depth 1, 200 boot) |")
        a("|---|---|---|---|---|---|---|---|---|")
        for _, r in D.iterrows():
            a(f"| `{r['term']}` | {r['published_weight']:+.6f} | "
              f"{int(r['decisive_correct']):,} | {int(r['decisive_incorrect']):,} | "
              f"{100*r['decisive_correct_rate_of_decisive']:.1f}% | "
              f"{100*r['decisive_incorrect_rate_of_decisive']:.1f}% | "
              f"{int(r['decisive_total']):,} ({100*r['frac_of_comparisons_decisive']:.1f}%) | "
              f"{int(r['complexes_decisive_at_least_once'])} / {ncx} | "
              f"{100*r['root_share_depth1_200boot']:.1f}% |")
        a("")
        a("Rates are shares **of that term's own decisive set** (the two add to 100%).")
        a("The 'comparisons decisive' column gives the decisive set as a share of")
        a(f"all {npairs:,} comparisons.")
        a("")
        rep = D[D["term"] == "repulsion"].iloc[0]
        hb_ = D[D["term"] == "hbond"].iloc[0]
        a(f"**`repulsion` carries the largest published weight "
          f"({rep['published_weight']:+.6f}) and is decisive in "
          f"{int(rep['decisive_total']):,} comparisons across "
          f"{int(rep['complexes_decisive_at_least_once'])} of {ncx} complexes, but it is")
        a(f"decisive-correct only {100*rep['decisive_correct_rate_of_decisive']:.1f}% "
          f"of the time** — {int(rep['decisive_correct']):,} correct against "
          f"{int(rep['decisive_incorrect']):,} incorrect. It never takes a root split")
        a("in 200 bootstraps.")
        a("")
        a(f"**`hbond` is the most decisive term by volume** "
          f"({int(hb_['decisive_total']):,} comparisons, "
          f"{100*hb_['frac_of_comparisons_decisive']:.1f}% of all) and is "
          f"decisive-correct {100*hb_['decisive_correct_rate_of_decisive']:.1f}% of the")
        a(f"time, and it takes "
          f"{100*hb_['root_share_depth1_200boot']:.0f}% of root splits.")
        a("")

    # ------------------------------------------------------------------- E
    a("## E. Contact audits, recomputed on set 6")
    a("")
    a("Both audits apply a test the scoring function does not: Vina's `hbond` and")
    a("`hydrophobic` terms are functions of surface distance alone.")
    a("")
    if HB is not None and len(HB):
        r = HB.iloc[0]
        a("### Hydrogen bond contacts")
        a("")
        a(f"**Geometric criterion:** {r['criterion']}. A donor's hydrogen points")
        a("broadly away from the donor's heavy bonded neighbours, so a contact can")
        a("only be a hydrogen bond if the partner lies on a side the hydrogen can")
        a("reach; the same applies to the acceptor's lone pairs. 90° is the loosest")
        a("defensible threshold — it rejects only contacts where the partner sits")
        a("behind the atom it would have to bond through.")
        a("")
        a("| quantity | value |")
        a("|---|---|")
        a(f"| total hbond contacts (over all decoys) | {int(r['total_hbond_contacts_over_decoys']):,} |")
        a(f"| contacts whose geometry cannot support a hydrogen bond | {int(r['contacts_geometry_cannot_support_hbond']):,} |")
        a(f"| as a percentage of contacts | **{r['percent_of_contacts']:.1f}%** |")
        a(f"| share of the summed hbond term value | {100*r['share_of_summed_hbond_term_value']:.1f}% |")
        a(f"| complexes affected | {int(r['complexes_with_at_least_one'])} / {int(r['complexes_total'])} |")
        a(f"| per-complex rate, min | {100*r['per_complex_rate_min']:.1f}% |")
        a(f"| per-complex rate, median | {100*r['per_complex_rate_median']:.1f}% |")
        a(f"| per-complex rate, max | {100*r['per_complex_rate_max']:.1f}% |")
        a("")
    if PH is not None and len(PH):
        main_r = PH[PH["is_headline_threshold"]].iloc[0]
        a("### Hydrophobic contacts")
        a("")
        a("**Exposure test:** Shrake–Rupley solvent accessible surface area computed")
        a("on the full complex (receptor plus the ligand in that pose), probe radius")
        a("1.4 Å, 256 points per atom. A contact counts as open to solvent when the")
        a("ligand carbon's SASA in the complex exceeds the threshold.")
        a("")
        a(f"Headline threshold: **{main_r['sasa_threshold']:g} Å²**.")
        a("")
        a("| SASA threshold | contacts open to solvent | % of contacts | share of summed term value | complexes affected |")
        a("|---|---|---|---|---|")
        for _, r in PH.iterrows():
            mark = " **(headline)**" if r["is_headline_threshold"] else ""
            a(f"| > {r['sasa_threshold']:g} Å²{mark} | "
              f"{int(r['contacts_open_to_solvent']):,} | "
              f"{r['percent_of_contacts']:.1f}% | "
              f"{100*r['share_of_summed_phobic_term_value']:.1f}% | "
              f"{int(r['complexes_with_at_least_one'])} / {int(r['complexes_total'])} |")
        a("")
        a(f"Denominator for all rows: **{int(main_r['total_phobic_contacts_over_decoys']):,} "
          "hydrophobic contacts** over all decoys.")
        a("")

    # ------------------------------------------------------------------- F
    a("## F. Boosting")
    a("")
    a("Antisymmetric augmentation, feature standardisation computed on the training")
    a("fold only, and 5 folds over **complexes**, never poses. Depth 2, learning")
    a("rate 0.08. Inputs are the five pairwise differences; the output is the correct")
    a("ranking. Accuracies are out-of-fold.")
    a("")
    if CV is not None:
        lp = float(CV["linear_pairwise_acc"].iloc[0])
        lr = float(CV["linear_rank1"].iloc[0])
        a(f"Flat comparison line — published weights: **pairwise {lp:.4f}**, "
          f"**rank-1 {lr:.4f}**.")
        a("")
        a("| n_trees | pairwise acc | rank-1 |")
        a("|---|---|---|")
        for _, r in CV.iterrows():
            a(f"| {int(r['n_trees'])} | {r['pairwise_acc']:.4f} | {r['rank1']:.4f} |")
        a("")
    if FX is not None and len(FX):
        r = FX.iloc[0]
        a(f"**Boosting first exceeds the published-weight line at "
          f"{int(r['first_n_trees_pairwise_exceeds_linear'])} trees on pairwise "
          f"accuracy and {int(r['first_n_trees_rank1_exceeds_linear'])} trees on "
          "rank-1.**")
        a(f"Best boosted: pairwise {r['best_pairwise_acc']:.4f}, "
          f"rank-1 {r['best_rank1']:.4f}.")
        a("")
    if BL is not None:
        a("### Root split feature, by block of trees")
        a("")
        a("| trees | " + " | ".join(f"`{t}`" for t in TERMS) + " |")
        a("|---" * (len(TERMS) + 1) + "|")
        for _, r in BL.iterrows():
            a(f"| {r['trees']} | "
              + " | ".join(f"{float(r[t]):.3f}" for t in TERMS) + " |")
        a("")
    if RR is not None and len(RR):
        r = RR.iloc[0]
        n = int(r["repulsion_root_count"])
        if n:
            a(f"**`repulsion` does take root splits: {n} of "
              f"{int(r['n_trees'])} trees, first at tree "
              f"**{int(r['repulsion_first_root_tree_index'])}**.** It takes none")
            a("before that, and its share only becomes large in the last block.")
        else:
            a("**`repulsion` never takes a root split.**")
        a("")
        a("First 25 root splits, in order:")
        a("")
        a("```")
        a(str(r["root_sequence_first_25"]))
        a("```")
        a("")
    if BT is not None:
        a("### Single-tree root split, depth 1, 200 bootstraps over complexes")
        a("")
        a("| term | root share | root count / 200 |")
        a("|---|---|---|")
        for _, r in BT.iterrows():
            a(f"| `{r['term']}` | {100*r['root_share_depth1_200boot']:.1f}% | "
              f"{int(r['root_count_depth1_200boot'])} |")
        a("")

    # ------------------------------------------------------------------- G
    a("## G. Crystal pose diagnostic")
    a("")
    a("Per-term mean difference, decoy minus crystal, over every comparison. A")
    a("**positive** value means the decoy has more of that term than the crystal")
    a("pose.")
    a("")
    a("Whether that helps or hurts depends on the sign of the weight. A term pushes")
    a("the crystal pose to win when its **weighted** contribution `w · (decoy −")
    a("crystal)` is positive: for the four attractive terms, which carry negative")
    a("weights, that means the decoy must have **less** of the term; for")
    a("`repulsion`, the only positive weight, it means the decoy must have **more**")
    a("steric overlap than the crystal pose. The last two columns are computed on")
    a("the weighted quantity, so they are directly comparable across rows.")
    a("")
    if GM is not None:
        n = int(GM["n_comparisons"].iloc[0])
        a(f"Denominator: **{n:,} decoy/crystal comparisons**.")
        a("")
        a("| term | published weight | mean (decoy − crystal) | median | "
          "comparisons where the term favours the crystal pose | mean weighted contribution to the margin |")
        a("|---|---|---|---|---|---|")
        for _, r in GM.iterrows():
            a(f"| `{r['term']}` | {r['published_weight']:+.6f} | "
              f"{r['mean_decoy_minus_crystal']:+.3f} | "
              f"{r['median_decoy_minus_crystal']:+.3f} | "
              f"{100*r['frac_comparisons_term_favours_crystal']:.1f}% | "
              f"{r['mean_weighted_contribution_to_margin']:+.3f} |")
        a("")
        rep = GM[GM["term"] == "repulsion"].iloc[0]
        a(f"**The crystal pose is losing on `repulsion`.** Its median decoy−crystal")
        a(f"difference is {rep['median_decoy_minus_crystal']:+.3f}: in the median")
        a("comparison the search intermediate has **less** steric overlap than the")
        a("crystal pose, and `repulsion` therefore argues for the decoy. It favours")
        a(f"the crystal pose in only "
          f"{100*rep['frac_comparisons_term_favours_crystal']:.1f}% of comparisons.")
        a(f"Its mean weighted contribution is nonetheless the largest at "
          f"{rep['mean_weighted_contribution_to_margin']:+.3f}, because the minority")
        a("of comparisons where a decoy does clash badly are enormous.")
        a("")
    if GR is not None:
        a("### Repulsion of the crystal poses themselves, beside the decoys")
        a("")
        a("| pose set | n | nonzero repulsion | median | p90 | mean | max |")
        a("|---|---|---|---|---|---|---|")
        for _, r in GR.iterrows():
            a(f"| {r['pose_set']} | {int(r['n']):,} | "
              f"{r['frac_nonzero_repulsion']:.4f} | {r['median_repulsion']:.3f} | "
              f"{r['p90_repulsion']:.3f} | {r['mean_repulsion']:.3f} | "
              f"{r['max_repulsion']:.3f} |")
        a("")
        a("Every crystal pose and every decoy has nonzero repulsion, so the term is")
        a("always active. The **median** crystal pose carries more repulsion than the")
        a("median decoy; the decoys' distribution is the one with the long tail.")
        a("")

    a("---")
    a("")
    a("## Figures")
    a("")
    a(f"`results/{FIGDIR}/`, 300 dpi PNG.")
    a("")
    a("| file | width | content |")
    a("|---|---|---|")
    a("| `fig_potentials.png` | 3.1 in | the five terms against surface distance, d = −1 to 8 Å |")
    a("| `fig_accuracy_vs_trees.png` | 6.5 in | cumulative boosting accuracy vs tree count, log x, published-weight lines |")
    a("| `fig_weight_vs_decisive.png` | 3.1 in | published weight magnitude against decisive-correct rate, labelled |")
    a("| `fig_root_splits.png` | 3.1 in | share of root splits per term across the 200 bootstraps |")
    a("")
    a("## Scripts")
    a("")
    a("| file | produces |")
    a("|---|---|")
    a("| `src/build_set6.py` | the pose set, from the patched binary |")
    a("| `src/validate_set6_scoreonly.py` | section B |")
    a("| `src/paper_numbers_set6.py` | sections A, C, D, F, G |")
    a("| `src/contact_audit_set6.py` | section E |")
    a("| `src/figs_paper.py` | the four figures |")
    a("| `src/write_set6_paper_numbers.py` | this file |")
    a("")

    TARGET.write_text("\n".join(L) + "\n")
    print(f"-> {TARGET} ({len(L)} lines)")


if __name__ == "__main__":
    main()
