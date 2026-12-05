"""Dump the pose coordinates the hbond-failure figure needs.

1G9V, crystal pose versus decoy 36.  The decoy is one of only two comparisons
where hbond is the ONLY decisive term and decides incorrectly: the crystal
pose makes a single marginal hydrogen bond and the decoy, 9.87 A away by RMSD,
picks up five.

Writes the two ligand poses as PDB and prints the contacts so the .pml can
name the atoms explicitly rather than re-deriving them.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pose
import scoring
import template

ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

CODE = "1G9V"
DECOY = 36
CUTOFF = 8.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t = pickle.load(open(DATA / "templates.pkl", "rb"))[CODE]
    rt = template.build_residue_types(template.collect_resnames())
    rec = template.build_receptor(CODE, rt)
    poses = pickle.load(open(RESULTS / "cache" /
                             "set6-vina-intermediates_v2.pkl", "rb"))[CODE]
    byid = {int(p["pose_id"]): p for p in poses}

    src = DATA / "PREP" / f"{CODE}_ligand.pdb"
    pose.write_pose(byid[0]["X"], src, out / f"{CODE}_cryst.pdb")
    pose.write_pose(byid[DECOY]["X"], src, out / f"{CODE}_decoy{DECOY}.pdb")
    print(f"wrote {out}/{CODE}_cryst.pdb and {CODE}_decoy{DECOY}.pdb")

    lig_pho, lig_don, lig_acc = scoring.type_flags(t["types"])
    rec_pho, rec_don, rec_acc = scoring.type_flags(rec["types"])
    R_lig = np.asarray(t["radii"], float)
    R_rec = np.asarray(rec["radii"], float)
    names = np.asarray(t["names"])

    for label, pid in (("crystal", 0), ("decoy", DECOY)):
        X = byid[pid]["X"]
        r = cdist(X, rec["X"])
        d = r - R_lig[:, None] - R_rec[None, :]
        pair = ((lig_don[:, None] & rec_acc[None, :]) |
                (lig_acc[:, None] & rec_don[None, :]))
        val = scoring.hbond(d)
        m = (r < CUTOFF) & pair & (val > 0)
        ii, jj = np.where(m)
        print(f"\n{label} (pose {pid}): {len(ii)} contacts, "
              f"hbond = {val[m].sum():.4f}")
        for k in np.argsort(-val[ii, jj]):
            i, j = ii[k], jj[k]
            print(f"  {val[i,j]:.4f}  r={r[i,j]:.3f}  {names[i]:>5s}  "
                  f"{rec['resname'][j]}{rec['resseq'][j]}/"
                  f"{rec['chain'][j]} {rec['names'][j]}")


if __name__ == "__main__":
    main()
