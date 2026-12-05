"""Section B: this implementation versus real Vina --score_only on set 6 poses.

The paper's Validation section says the decoys "were scored by this work's
re-implementation of Vina to validate that the two behave the same way". That
requires both programs to score the SAME coordinates. The set 5 agreement
numbers did not do this: they compared Vina's reported DOCKING score, which
carries a torsion penalty and is normalised per output mode, against this
implementation's intermolecular score. Those are different quantities.

Here every set 6 pose is written back out as PDBQT with its typing pinned, and
real Vina is asked for its intermolecular energy on exactly those coordinates,
term by term.

Vina's individual term values are recovered by isolating one term at a time:
set four of the five weights to zero and the intermolecular energy is w_k * F_k,
so F_k follows by division.  c_inter then follows as sum_k w_k F_k rather than
needing a sixth call; that identity is CHECKED against a direct call on a
sample rather than assumed.
"""

import argparse
import multiprocessing as mp
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scoring
import template

ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUT = RESULTS / "set6"

ENV_BIN = Path(sys.executable).parent
OBABEL = str(ENV_BIN / "obabel") if (ENV_BIN / "obabel").exists() else "obabel"
VINA = str(ENV_BIN / "vina") if (ENV_BIN / "vina").exists() else "vina"

TERMS = list(scoring.TERMS)

# The published weights at full precision.  scoring.VINA_WEIGHTS is rounded to
# the 3-4 significant figures Table 1 DISPLAYS, which is not the same thing as
# the weights as published.
VINA_EXACT = {"gauss1": -0.035579, "gauss2": -0.005156,
              "repulsion": 0.840245, "hydrophobic": -0.035069,
              "hbond": -0.587439}

# Vina's CLI spells the hbond weight "hydrogen".
FLAG = {"gauss1": "gauss1", "gauss2": "gauss2", "repulsion": "repulsion",
        "hydrophobic": "hydrophobic", "hbond": "hydrogen"}


METAL_AD = {"Zn", "Ca", "Mg", "Mn", "Fe", "Cu", "Ni", "Co", "Cd", "Hg",
            "K", "Na"}


def obabel(src, dst, extra):
    subprocess.run([OBABEL, str(src), "-O", str(dst), "-p", "7.4"] + extra,
                   check=True, capture_output=True)


def respin_with_h(template_pdbqt, names, X, out):
    """Rewrite a PDBQT with new coordinates, re-placing polar H on their parent.

    validate_vina.respin leaves polar hydrogens at their crystal positions, on
    the stated grounds that they "carry no radius and enter no term; Vina reads
    them only as a flag that the heavy atom they are bonded to is a donor".
    That reasoning fails once the heavy atoms MOVE. Vina rebuilds the bond
    graph from interatomic distances (model::assign_bonds), and decides donor
    status from bonded_to_HD and carbon hydrophobicity from
    bonded_to_heteroatom. A hydrogen left behind at the crystal position is
    stranded: its parent nitrogen stops counting as a donor and Vina's hbond
    term silently drops. Measured on set 6 poses that artefact reached 2.5
    hbond units and dragged the hbond correlation down to 0.76.

    Each polar H is therefore re-placed on its parent, at the crystal bond
    length, pointing along the parent's free direction -- away from the mean of
    the parent's bonded heavy neighbours. Two cheaper schemes were tried and
    rejected: leaving H at the crystal position (breaks hbond, above), and
    keeping the unrotated crystal parent->H offset, which preserves the bond
    length but can drop the hydrogen next to an unrelated atom and so perturbs
    the distance-derived bond graph -- that inflated Vina's hydrophobic term on
    some poses (21.99 -> 24.72 on one) and pushed the hydrophobic MAD from
    0.030 to 0.816. The free-direction placement reproduces both terms.
    """
    lines = list(open(template_pdbqt))
    recs = [(i, l) for i, l in enumerate(lines)
            if l.startswith(("ATOM", "HETATM"))]
    row = {n: k for k, n in enumerate(names)}

    crystal = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                        for _, l in recs])
    tmpl_row = [row.get(l[12:16].strip()) for _, l in recs]
    is_h = [l[77:].strip() in ("H", "HD", "HS") for _, l in recs]

    heavy = [k for k in range(len(recs)) if not is_h[k]]
    tree = cKDTree(crystal[heavy])

    new = [None] * len(recs)
    for k in range(len(recs)):
        if not is_h[k] and tmpl_row[k] is not None:
            new[k] = X[tmpl_row[k]]

    for k in range(len(recs)):
        if not is_h[k]:
            continue
        parent = heavy[int(tree.query(crystal[k])[1])]
        if tmpl_row[parent] is None:
            new[k] = crystal[k]
            continue
        bond_length = float(np.linalg.norm(crystal[k] - crystal[parent]))
        neighbours = [heavy[m]
                      for m in tree.query_ball_point(crystal[parent], 1.8)
                      if heavy[m] != parent and tmpl_row[heavy[m]] is not None]
        if neighbours:
            direction = X[tmpl_row[parent]] - np.mean(
                [X[tmpl_row[n]] for n in neighbours], axis=0)
            norm = float(np.linalg.norm(direction))
            direction = (direction / norm if norm > 1e-6
                         else np.array([0.0, 0.0, 1.0]))
        else:
            direction = np.array([0.0, 0.0, 1.0])
        new[k] = X[tmpl_row[parent]] + direction * bond_length

    out_lines = list(lines)
    for k, (i, l) in enumerate(recs):
        if new[k] is None:
            continue
        x, y, z = new[k]
        out_lines[i] = f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}"
    out.write_text("".join(out_lines))


def vina_receptor_flags(rec_pdbqt, rec_X):
    """(donor, acceptor) as VINA sees the receptor, aligned to rec_X's order.

    Vina's view comes from the PDBQT autodock types: OA/NA/SA are acceptors, an
    N/O/S is a donor if a polar hydrogen sits within bonding distance, and a
    metal maps to Vina's Met_D donor type with no hydrogen involved. This is
    only used as a DIAGNOSTIC, to separate a disagreement about atom typing
    from a disagreement about the hbond function itself.
    """
    heavy, hyd = [], []
    for line in open(rec_pdbqt):
        if line.startswith(("ATOM", "HETATM")):
            ad = line[77:].strip()
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            (hyd if ad in ("H", "HD", "HS") else heavy).append((ad, xyz))
    if not heavy:
        return None, None
    Xh = np.array([h[1] for h in heavy])
    ads = [h[0] for h in heavy]

    acceptor = np.array([a in ("OA", "NA", "SA") for a in ads])
    donor = np.zeros(len(heavy), dtype=bool)
    if hyd:
        tree = cKDTree(np.array([h[1] for h in hyd]))
        for i, a in enumerate(ads):
            if a and a[0] in ("N", "O", "S"):
                if len(tree.query_ball_point(Xh[i], 1.3)) > 0:
                    donor[i] = True
    donor |= np.array([a in METAL_AD for a in ads])

    d, idx = cKDTree(Xh).query(rec_X)
    if d.max() > 0.05:
        return None, None
    return donor[idx], acceptor[idx]


def hbond_with_flags(X, t, rec, rec_donor, rec_acceptor):
    _, lig_donor, lig_acceptor = scoring.type_flags(t["types"])
    R_lig = np.asarray(t["radii"], dtype=float)
    R_rec = np.asarray(rec["radii"], dtype=float)
    r = cdist(X, rec["X"])
    d = r - R_lig[:, None] - R_rec[None, :]
    pair = ((lig_donor[:, None] & rec_acceptor[None, :]) |
            (lig_acceptor[:, None] & rec_donor[None, :]))
    return float(scoring.hbond(d)[(r < scoring.CUTOFF) & pair].sum())


def vina_inter(rec_pdbqt, lig_pdbqt, weights):
    cmd = [VINA, "--score_only", "--receptor", str(rec_pdbqt),
           "--ligand", str(lig_pdbqt), "--autobox"]
    for term, flag in FLAG.items():
        cmd += [f"--weight_{flag}", repr(weights[term])]
    out = subprocess.run(cmd, check=True, capture_output=True,
                         text=True).stdout
    for line in out.splitlines():
        if "Final Intermolecular Energy" in line:
            return float(line.split(":")[1].split()[0])
    raise RuntimeError("no intermolecular energy in vina output")


def vina_five_terms(rec_pdbqt, lig_pdbqt):
    got = {}
    for term in TERMS:
        w = {t: 0.0 for t in TERMS}
        w[term] = VINA_EXACT[term]
        got[term] = vina_inter(rec_pdbqt, lig_pdbqt, w) / VINA_EXACT[term]
    return got


def one_complex(job):
    code, rows, check_identity, per_term_ids, suffix = job
    with open(DATA / "templates.pkl", "rb") as fh:
        t = pickle.load(fh)[code]
    names = list(t["names"])

    residue_types = template.build_residue_types(template.collect_resnames())
    rec_struct = template.build_receptor(code, residue_types)

    out_rows = []
    identity_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rec = tmp / "rec.pdbqt"
        tmpl = tmp / "tmpl.pdbqt"
        try:
            obabel(DATA / "RECEPTOR" / f"{code}_receptor.pdb", rec, ["-xr"])
            obabel(DATA / "PREP" / f"{code}_ligand.pdb", tmpl,
                   ["--partialcharge", "gasteiger"])
        except subprocess.CalledProcessError:
            return code, [], []

        v_donor, v_acceptor = vina_receptor_flags(rec, rec_struct["X"])

        for r in rows:
            pid = int(r["pose_id"])
            lig = tmp / f"p{pid}.pdbqt"
            respin_with_h(tmpl, names, r["X"], lig)

            # Behaviour only needs c_inter: every decision the scoring function
            # makes -- which pose outranks which, which is top, whether the
            # crystal pose beats a decoy -- depends on the SUM, not on the five
            # terms separately.  That is one vina call instead of five.
            # The per-term breakdown is still needed for two things, so it is
            # run on a subset: the term-by-term agreement table, and re-running
            # the decisive-set probe on Vina's own term values, which has to
            # decompose the score to zero a weight.
            want_terms = per_term_ids is None or pid in per_term_ids
            c_mine = sum(VINA_EXACT[k] * r["inter"][k] for k in TERMS)
            F = None
            try:
                if want_terms:
                    F = vina_five_terms(rec, lig)
                    c_vina = sum(VINA_EXACT[k] * F[k] for k in TERMS)
                else:
                    c_vina = vina_inter(rec, lig, VINA_EXACT)
            except (subprocess.CalledProcessError, RuntimeError):
                continue
            row = {"code": code, "pose_id": pid,
                   "rmsd": float(r["rmsd"]),
                   "vina_c_inter": c_vina, "mine_c_inter": c_mine,
                   "has_terms": F is not None}
            for k in TERMS:
                row["vina_" + k] = F[k] if F is not None else np.nan
                row["mine_" + k] = float(r["inter"][k])
            # Diagnostic: my hbond geometry and functional form, but Vina's own
            # donor/acceptor assignment.  Separates "we disagree about which
            # atoms are donors" from "we disagree about the hbond function".
            if v_donor is not None:
                row["mine_hbond_vina_typing"] = hbond_with_flags(
                    r["X"], t, rec_struct, v_donor, v_acceptor)
            out_rows.append(row)

            if check_identity and F is not None and len(identity_rows) < 2:
                direct = vina_inter(rec, lig, VINA_EXACT)
                identity_rows.append({
                    "code": code, "pose_id": int(r["pose_id"]),
                    "c_inter_direct_call": direct,
                    "c_inter_from_five_terms": c_vina,
                    "abs_diff": abs(direct - c_vina)})

    return code, out_rows, identity_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--identity-complexes", type=int, default=6,
                    help="how many complexes also get the direct c_inter call")
    ap.add_argument("--suffix", default="",
                    help="which pose set to score, e.g. _v2")
    ap.add_argument("--per-term-poses", type=int, default=20,
                    help="poses per complex that also get the 5 term-isolating "
                         "calls; 0 means every pose")
    args = ap.parse_args()

    with open(RESULTS / "cache" /
              f"set6-vina-intermediates{args.suffix}.pkl", "rb") as fh:
        pool = pickle.load(fh)
    codes = sorted(pool)
    if args.limit:
        codes = codes[:args.limit]

    rng = np.random.default_rng(0)
    jobs = []
    for i, c in enumerate(codes):
        ids = [int(p["pose_id"]) for p in pool[c]]
        if args.per_term_poses <= 0 or len(ids) <= args.per_term_poses:
            pick = None if args.per_term_poses <= 0 else set(ids)
        else:
            # Always keep the crystal pose, then a random draw of decoys.
            decoys = [p for p in ids if p != 0]
            chosen = rng.choice(decoys, size=args.per_term_poses - 1,
                                replace=False)
            pick = {0} | {int(x) for x in chosen}
        jobs.append((c, pool[c], i < args.identity_complexes, pick,
                     args.suffix))

    print(f"scoring {sum(len(pool[c]) for c in codes)} poses across "
          f"{len(codes)} complexes with real vina --score_only, "
          f"{args.workers} workers", flush=True)

    all_rows, ident = [], []
    with mp.Pool(args.workers) as p:
        for n, (code, rows, irows) in enumerate(
                p.imap_unordered(one_complex, jobs), 1):
            all_rows += rows
            ident += irows
            print(f"  [{n:3d}/{len(codes)}] {code}  {len(rows)} poses scored",
                  flush=True)

    A = pd.DataFrame(all_rows).sort_values(["code", "pose_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / f"scoreonly_per_pose{args.suffix}.csv", index=False)

    I = pd.DataFrame(ident)
    if len(I):
        I.to_csv(OUT / f"scoreonly_identity_check{args.suffix}.csv",
                 index=False)
        print()
        print("c_inter identity check (sum of isolated terms vs direct call)")
        print(f"  poses checked      : {len(I)}")
        print(f"  max abs difference : {I['abs_diff'].max():.6f} kcal/mol")

    # ------------------------------------------------------------- statistics
    stat_rows = []

    def agree(label, v, m):
        v = np.asarray(v, dtype=float)
        m = np.asarray(m, dtype=float)
        ok = np.isfinite(v) & np.isfinite(m)
        v, m = v[ok], m[ok]
        pear = float(np.corrcoef(v, m)[0, 1]) if len(v) > 1 else np.nan
        return {"quantity": label, "n_poses": int(len(v)),
                "pearson_r": pear,
                "mean_abs_diff": float(np.abs(m - v).mean()),
                "max_abs_diff": float(np.abs(m - v).max()),
                "mean_signed_diff_mine_minus_vina": float((m - v).mean())}

    stat_rows.append(agree("c_inter (kcal/mol)",
                           A["vina_c_inter"], A["mine_c_inter"]))
    WT = A[A["has_terms"]] if "has_terms" in A.columns else A
    for k in TERMS:
        stat_rows.append(agree(f"{k} (raw term value)",
                               WT["vina_" + k], WT["mine_" + k]))
    if "mine_hbond_vina_typing" in A.columns:
        stat_rows.append(agree("hbond (using VINA's donor/acceptor typing)",
                               WT["vina_hbond"], WT["mine_hbond_vina_typing"]))
    S = pd.DataFrame(stat_rows)

    # top pose agreement, per complex, over DECOYS AND THE CRYSTAL POSE
    same = []
    for code, sub in A.groupby("code"):
        iv = sub["vina_c_inter"].idxmin()
        im = sub["mine_c_inter"].idxmin()
        same.append({"code": code,
                     "n_poses": len(sub),
                     "vina_top_pose_id": int(sub.loc[iv, "pose_id"]),
                     "mine_top_pose_id": int(sub.loc[im, "pose_id"]),
                     "same_top_pose": bool(sub.loc[iv, "pose_id"]
                                           == sub.loc[im, "pose_id"])})
    T = pd.DataFrame(same)
    T.to_csv(OUT / f"scoreonly_top_pose{args.suffix}.csv", index=False)
    S.to_csv(OUT / f"scoreonly_agreement{args.suffix}.csv", index=False)

    print()
    print(S.to_string(index=False))
    print()
    print(f"  complexes                     : {len(T)}")
    print(f"  same top pose (vina vs mine)  : "
          f"{T['same_top_pose'].mean():.4f} "
          f"({int(T['same_top_pose'].sum())} of {len(T)})")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
