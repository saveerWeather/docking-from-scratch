"""Section E: contact audits on set 6.

Vina's hbond and hydrophobic terms are functions of the surface distance ALONE.
Neither consults an angle, and neither consults whether the contact is buried or
sitting in open solvent. This script counts how often that matters, by applying
to every contributing contact a test the scoring function itself does not apply.

CRITERION 1 -- hydrogen bond geometry (the antecedent angle test)
----------------------------------------------------------------
A donor D carries at least one hydrogen. This implementation never represents
hydrogens, so the direction of that hydrogen is inferred from the donor's heavy
bonded neighbours B: the hydrogen points broadly away from them. A contact
D...A can only be a hydrogen bond if the acceptor lies on the side of D the
hydrogen can reach, so the test is

    angle(B - D - A) >= 90 degrees   for every heavy neighbour B of D

and symmetrically at the acceptor, whose lone pairs point away from ITS heavy
neighbours. A contact failing either side is counted as geometrically unable to
support a hydrogen bond. 90 degrees is the loosest defensible threshold: it only
rejects contacts where the partner sits BEHIND the atom it would have to bond
through, which no hydrogen bond can do.

CRITERION 2 -- hydrophobic burial (Shrake-Rupley solvent accessibility)
----------------------------------------------------------------------
The hydrophobic term is meant to reward the burial of nonpolar surface, which
pays off because water is excluded. A contact between two carbons that are both
still bathed in solvent collects the same reward while displacing no water.
Exposure is measured by Shrake-Rupley solvent accessible surface area, computed
on the FULL complex (receptor plus the ligand in that pose), probe radius
1.4 A, 256 points per atom. A hydrophobic contact is counted as open to solvent
when the ligand carbon's SASA in the complex exceeds 10 A^2. The 5 and 20 A^2
thresholds are reported alongside so the choice can be seen rather than
trusted.
"""

import argparse
import multiprocessing as mp
import pickle
import sys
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
OUT = RESULTS / "set6_paper"
SUFFIX = ""

TERMS = list(scoring.TERMS)
CUTOFF = scoring.CUTOFF

ANGLE_MIN_DEG = 90.0
BOND_MAX = 1.9          # heavy-atom covalent bond ceiling, in angstroms
PROBE = 1.4
N_SPHERE = 256
SASA_THRESHOLDS = (5.0, 10.0, 20.0)
SASA_MAIN = 10.0
DECOY_MIN_RMSD = 2.0


def say(m=""):
    print(m, flush=True)


def sphere_points(n):
    """n roughly uniform points on the unit sphere, golden spiral."""
    i = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.cos(theta) * np.sin(phi),
                            np.sin(theta) * np.sin(phi),
                            np.cos(phi)])


UNIT = sphere_points(N_SPHERE)


def sasa_for(idx_of_interest, X_all, radii_all):
    """Shrake-Rupley SASA (A^2) for the atoms named in idx_of_interest."""
    tree = cKDTree(X_all)
    out = np.zeros(len(idx_of_interest))
    rmax = float(np.max(radii_all)) + PROBE
    for k, i in enumerate(idx_of_interest):
        ri = radii_all[i] + PROBE
        pts = X_all[i] + ri * UNIT
        near = tree.query_ball_point(X_all[i], ri + rmax)
        near = [j for j in near if j != i]
        if near:
            d = cdist(pts, X_all[near])
            blocked = (d < (radii_all[near] + PROBE)[None, :]).any(axis=1)
            free = float((~blocked).sum()) / N_SPHERE
        else:
            free = 1.0
        out[k] = 4.0 * np.pi * ri * ri * free
    return out


def heavy_neighbours(X, max_bond=BOND_MAX):
    """Index lists of covalently bonded heavy neighbours, by distance."""
    tree = cKDTree(X)
    pairs = tree.query_pairs(max_bond)
    nb = [[] for _ in range(len(X))]
    for i, j in pairs:
        nb[i].append(j)
        nb[j].append(i)
    return nb


def angle_ok(center, partner, neighbour_positions):
    """True if the partner is reachable: every B-center-partner angle >= 90."""
    if len(neighbour_positions) == 0:
        return True
    v_p = partner - center
    n_p = np.linalg.norm(v_p)
    if n_p < 1e-6:
        return False
    v_p = v_p / n_p
    for B in neighbour_positions:
        v_b = B - center
        n_b = np.linalg.norm(v_b)
        if n_b < 1e-6:
            continue
        cos = float(np.dot(v_b / n_b, v_p))
        cos = max(-1.0, min(1.0, cos))
        if np.degrees(np.arccos(cos)) < ANGLE_MIN_DEG:
            return False
    return True


def one_complex(job):
    # The suffix travels INSIDE the job, not in a module global: macOS spawns
    # worker processes rather than forking them, so globals set in main() are
    # not inherited and a global would silently read the wrong pose set.
    code, suffix, selected = job
    with open(DATA / "templates.pkl", "rb") as fh:
        t = pickle.load(fh)[code]
    residue_types = template.build_residue_types(template.collect_resnames())
    rec = template.build_receptor(code, residue_types)

    with open(RESULTS / "cache" /
              f"set6-vina-intermediates{suffix}.pkl", "rb") as fh:
        poses = pickle.load(fh)[code]

    lig_phobic, lig_donor, lig_acceptor = scoring.type_flags(t["types"])
    rec_phobic, rec_donor, rec_acceptor = scoring.type_flags(rec["types"])
    R_lig = np.asarray(t["radii"], dtype=float)
    R_rec = np.asarray(rec["radii"], dtype=float)

    # Prune the receptor to what any pose can reach, then build its bond graph
    # once.  Receptor atoms never move, so neither does the graph.
    allX = np.vstack([p["X"] for p in poses])
    lo, hi = allX.min(axis=0) - 12.0, allX.max(axis=0) + 12.0
    keep = np.all((rec["X"] >= lo) & (rec["X"] <= hi), axis=1)
    kidx = np.where(keep)[0]
    rX = rec["X"][kidx]
    rR = R_rec[kidx]
    r_don = rec_donor[kidx]
    r_acc = rec_acceptor[kidx]
    r_pho = rec_phobic[kidx]
    r_nb = heavy_neighbours(rX)

    lig_nb_crystal = heavy_neighbours(t["X0"])

    rows = []
    for p in poses:
        if p["pose_id"] != 0 and p["rmsd"] < DECOY_MIN_RMSD:
            continue
        # Use exactly the poses the fixed-count subsample kept, so section E
        # shares its denominator with sections A, C, D, F and G.
        if selected is not None and int(p["pose_id"]) not in selected:
            continue
        X = p["X"]
        r = cdist(X, rX)
        d = r - R_lig[:, None] - rR[None, :]
        within = r < CUTOFF

        # ---------------------------------------------------- hbond contacts
        hb_pair = ((lig_donor[:, None] & r_acc[None, :]) |
                   (lig_acceptor[:, None] & r_don[None, :]))
        hb_val = scoring.hbond(d)
        hb_mask = within & hb_pair & (hb_val > 0)
        hb_i, hb_j = np.where(hb_mask)

        n_hb = len(hb_i)
        n_hb_bad = 0
        hb_bad_value = 0.0
        hb_total_value = 0.0
        for i, j in zip(hb_i, hb_j):
            v = float(hb_val[i, j])
            hb_total_value += v
            lig_ok = angle_ok(X[i], rX[j], X[lig_nb_crystal[i]])
            rec_ok = angle_ok(rX[j], X[i], rX[r_nb[j]])
            if not (lig_ok and rec_ok):
                n_hb_bad += 1
                hb_bad_value += v

        # ---------------------------------------------- hydrophobic contacts
        ph_pair = lig_phobic[:, None] & r_pho[None, :]
        ph_val = scoring.hydrophobic(d)
        ph_mask = within & ph_pair & (ph_val > 0)
        ph_i, ph_j = np.where(ph_mask)
        n_ph = len(ph_i)
        ph_total_value = float(ph_val[ph_mask].sum())

        exposed_counts = {th: 0 for th in SASA_THRESHOLDS}
        exposed_value = {th: 0.0 for th in SASA_THRESHOLDS}
        if n_ph:
            lig_carbons = sorted(set(ph_i.tolist()))
            X_all = np.vstack([X, rX])
            R_all = np.concatenate([R_lig, rR])
            sasa = sasa_for(lig_carbons, X_all, R_all)
            sasa_of = dict(zip(lig_carbons, sasa))
            for i, j in zip(ph_i, ph_j):
                v = float(ph_val[i, j])
                s = sasa_of[i]
                for th in SASA_THRESHOLDS:
                    if s > th:
                        exposed_counts[th] += 1
                        exposed_value[th] += v

        row = {"code": code, "pose_id": int(p["pose_id"]),
               "is_crystal": p["pose_id"] == 0,
               "rmsd": float(p["rmsd"]),
               "n_hbond_contacts": n_hb,
               "n_hbond_contacts_bad_geometry": n_hb_bad,
               "hbond_value_total": hb_total_value,
               "hbond_value_bad_geometry": hb_bad_value,
               "n_phobic_contacts": n_ph,
               "phobic_value_total": ph_total_value}
        for th in SASA_THRESHOLDS:
            row[f"n_phobic_exposed_sasa_gt{th:g}"] = exposed_counts[th]
            row[f"phobic_value_exposed_sasa_gt{th:g}"] = exposed_value[th]
        rows.append(row)

    return rows


def main():
    global SUFFIX, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    SUFFIX = args.suffix
    OUT = RESULTS / f"set6_paper{args.suffix}"

    with open(RESULTS / "cache" /
              f"set6-vina-intermediates{args.suffix}.pkl", "rb") as fh:
        codes = sorted(pickle.load(fh))
    if args.limit:
        codes = codes[:args.limit]

    say(f"contact audit over {len(codes)} complexes, {args.workers} workers")
    rows = []
    with mp.Pool(args.workers) as pool:
        sel_path = OUT / "selected_poses.csv"
        selected = None
        if sel_path.exists():
            sp = pd.read_csv(sel_path)
            selected = {c: set(g["pose_id"].astype(int))
                        for c, g in sp.groupby("code")}
            codes = [c for c in codes if c in selected]
            say(f"  honouring {sel_path.name}: {len(codes)} complexes")
        jobs = [(c, args.suffix, selected[c] if selected else None)
                for c in codes]
        for n, got in enumerate(pool.imap_unordered(one_complex, jobs), 1):
            rows += got
            say(f"  [{n:3d}/{len(codes)}] {got[0]['code'] if got else '?'}")

    A = pd.DataFrame(rows).sort_values(["code", "pose_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "E_contact_audit_per_pose.csv", index=False)

    dec = A[~A["is_crystal"]]

    # ------------------------------------------------------------ hbond summary
    tot = int(dec["n_hbond_contacts"].sum())
    bad = int(dec["n_hbond_contacts_bad_geometry"].sum())
    per = dec.groupby("code")[["n_hbond_contacts",
                               "n_hbond_contacts_bad_geometry"]].sum()
    per_rate = (per["n_hbond_contacts_bad_geometry"]
                / per["n_hbond_contacts"].replace(0, np.nan))
    hb = pd.DataFrame([{
        "criterion": f"antecedent angle >= {ANGLE_MIN_DEG:g} deg at donor and acceptor",
        "total_hbond_contacts_over_decoys": tot,
        "contacts_geometry_cannot_support_hbond": bad,
        "percent_of_contacts": 100.0 * bad / tot if tot else np.nan,
        "share_of_summed_hbond_term_value":
            float(dec["hbond_value_bad_geometry"].sum()
                  / dec["hbond_value_total"].sum())
            if dec["hbond_value_total"].sum() else np.nan,
        "complexes_with_at_least_one": int((per["n_hbond_contacts_bad_geometry"] > 0).sum()),
        "complexes_total": int(len(per)),
        "per_complex_rate_min": float(per_rate.min()),
        "per_complex_rate_median": float(per_rate.median()),
        "per_complex_rate_max": float(per_rate.max()),
    }])

    # ------------------------------------------------------- phobic summary
    ptot = int(dec["n_phobic_contacts"].sum())
    prows = []
    for th in SASA_THRESHOLDS:
        nc = int(dec[f"n_phobic_exposed_sasa_gt{th:g}"].sum())
        pv = float(dec[f"phobic_value_exposed_sasa_gt{th:g}"].sum())
        pc = dec.groupby("code")[f"n_phobic_exposed_sasa_gt{th:g}"].sum()
        prows.append({
            "criterion": f"ligand carbon SASA in complex > {th:g} A^2 "
                         f"(Shrake-Rupley, probe {PROBE} A, {N_SPHERE} pts)",
            "sasa_threshold": th,
            "is_headline_threshold": th == SASA_MAIN,
            "total_phobic_contacts_over_decoys": ptot,
            "contacts_open_to_solvent": nc,
            "percent_of_contacts": 100.0 * nc / ptot if ptot else np.nan,
            "share_of_summed_phobic_term_value":
                pv / dec["phobic_value_total"].sum()
                if dec["phobic_value_total"].sum() else np.nan,
            "complexes_with_at_least_one": int((pc > 0).sum()),
            "complexes_total": int(dec["code"].nunique()),
        })
    ph = pd.DataFrame(prows)

    hb.to_csv(OUT / "E_hbond_geometry.csv", index=False)
    ph.to_csv(OUT / "E_phobic_exposure.csv", index=False)

    say()
    say("HYDROGEN BOND CONTACTS")
    say(hb.T.to_string())
    say()
    say("HYDROPHOBIC CONTACTS")
    say(ph.T.to_string())
    say(f"-> {OUT}")


if __name__ == "__main__":
    main()
