import argparse
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pose
import scoring
import template

ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"

# obabel lives in the conda env's bin, which is not on the PATH a subprocess
# inherits unless the env is activated.  vina is NOT resolved this way: the
# patched binary is passed in on the command line, because the whole point of
# set 6 is that it was produced by a different binary from set 5.
ENV_BIN = Path(sys.executable).parent
OBABEL = str(ENV_BIN / "obabel") if (ENV_BIN / "obabel").exists() else "obabel"

TERMS = list(scoring.TERMS)
VINA_EXACT = {"gauss1": -0.035579, "gauss2": -0.005156,
              "repulsion": 0.840245, "hydrophobic": -0.035069,
              "hbond": -0.587439}

# One search per complex at Vina's DEFAULT exhaustiveness.  Set 5 needed 8
# seeds at exhaustiveness 32 because it could only keep the handful of output
# modes each run reports; a single default run dumps on the order of 1e5
# candidates, so more seeds would buy nothing but disk.
SEED = 1
EXHAUSTIVENESS = 8
NUM_MODES = 20
ENERGY_RANGE = 10.0
CPU = 4

# Candidates are drawn uniformly at random from the whole dump into a working
# pool, and the filters are applied to that pool.  Filtering 1e5 poses directly
# would cost 1e5 symmetry-corrected RMSDs per complex for no gain, and a
# uniform draw followed by filtering has the same distribution as filtering
# followed by a uniform draw.
WORKING_POOL = 600
SUBSAMPLE_SEED = 20261204

# Set 6 v1 capped each complex at set 5's decoy count so the two sets would
# compare like for like.  That cap, not the search, is what produced the
# uneven per-complex counts: 80 of 84 complexes hit their cap exactly, and the
# smallest (11 decoys) was simply a complex whose set 5 target was 11.  A
# uniform cap makes rank-1 mean one thing across complexes.
UNIFORM_CAP = None

DEDUPE_RMSD = 0.5
DECOY_MIN_RMSD = 2.0


def say(m=""):
    print(m, flush=True)


def obabel(src, dst, extra):
    subprocess.run([OBABEL, str(src), "-O", str(dst), "-p", "7.4"] + extra,
                   check=True, capture_output=True)


def autobox_from_crystal(X0, margin=5.0):
    lo = X0.min(axis=0) - margin
    hi = X0.max(axis=0) + margin
    centre = 0.5 * (lo + hi)
    size = hi - lo
    # Vina refuses a degenerate axis; a flat ligand can give one.
    size = np.maximum(size, 8.0)
    return centre, size


def run_patched_vina(vina_bin, dump_path, rec_pdbqt, lig_pdbqt, out_pdbqt,
                     box_centre, box_size):
    cmd = [str(vina_bin),
           "--receptor", str(rec_pdbqt),
           "--ligand", str(lig_pdbqt),
           "--out", str(out_pdbqt),
           "--seed", str(SEED),
           "--exhaustiveness", str(EXHAUSTIVENESS),
           "--num_modes", str(NUM_MODES),
           "--energy_range", str(ENERGY_RANGE),
           "--cpu", str(CPU),
           "--center_x", f"{box_centre[0]:.3f}",
           "--center_y", f"{box_centre[1]:.3f}",
           "--center_z", f"{box_centre[2]:.3f}",
           "--size_x", f"{box_size[0]:.3f}",
           "--size_y", f"{box_size[1]:.3f}",
           "--size_z", f"{box_size[2]:.3f}"]
    env = dict(os.environ)
    env["VINA_DUMP_INTERMEDIATES"] = str(dump_path)
    subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)


def read_dump(path, wanted_names, n_draw, rng):
    """Uniform random draw of candidates from a patched-vina dump.

    Returns (coords_in_template_order, search_energy, step) per candidate, plus
    the total number of candidates the file held and their energies.

    Reservoir sampling, so the file is read once and never held in memory.  The
    POSE coordinates are in Vina's internal atom order; ATOMMAP gives the
    mapping from that order back to input atom names, so coordinates are placed
    into the template's row order by name and nothing is assumed about file
    order.
    """
    name_to_coord_index = {}
    n_atoms = None
    reservoir = []
    all_energies = []
    n_seen = 0

    with open(path) as fh:
        for line in fh:
            if line.startswith("ATOMMAP"):
                parts = line.split()
                # An atom with a blank name in the PDBQT would give 2 fields.
                if len(parts) >= 3:
                    name_to_coord_index[parts[2]] = int(parts[1])
            elif line.startswith("NATOMS"):
                n_atoms = int(line.split()[1])
            elif line.startswith("POSE"):
                parts = line.split()
                energy = float(parts[2])
                all_energies.append(energy)
                n_seen += 1
                if len(reservoir) < n_draw:
                    reservoir.append((parts, energy))
                else:
                    j = rng.integers(0, n_seen)
                    if j < n_draw:
                        reservoir[j] = (parts, energy)

    missing = [n for n in wanted_names if n not in name_to_coord_index]
    if missing:
        raise RuntimeError(f"dump has no ATOMMAP for atoms {missing[:5]}")
    order = [name_to_coord_index[n] for n in wanted_names]

    out = []
    for parts, energy in reservoir:
        flat = np.array([float(x) for x in parts[3:]], dtype=float)
        X_internal = flat.reshape(n_atoms, 3)
        out.append((X_internal[order], energy, int(parts[1])))

    return out, n_seen, np.array(all_energies)


def score_pose(X, t, rec):
    F_inter = scoring.term_values(X, t["types"], t["radii"],
                                  rec["X"], rec["types"], rec["radii"])
    F_intra = scoring.term_values_intra(X, t["types"], t["radii"],
                                        t["intra_mask"])
    return F_inter, F_intra


def dedupe(t, entries, tol, limit):
    """Greedy: keep a pose only if it is at least `tol` from everything kept.

    Processed in the order the uniform draw produced, NOT sorted by energy.
    Sorting by energy here would bias set 6 toward the good minima and quietly
    undo the uniform sampling; set 5 could sort because it was keeping all of a
    much smaller pool.  Stops once `limit` poses are kept.
    """
    kept = []
    for X, energy, step in entries:
        ok = True
        for X_kept, _, _ in kept:
            if pose.symm_rmsd(t, X, X_kept) < tol:
                ok = False
                break
        if ok:
            kept.append((X, energy, step))
            if len(kept) >= limit:
                break
    return kept


def target_counts(codes, uniform_cap=None):
    """How many decoys to keep per complex.

    With uniform_cap set, every complex gets the same ceiling, so rank-1 is a
    comparison against the same size field everywhere.  Without it, the cap is
    set 5's per-complex count, which is what set 6 v1 did.
    """
    if uniform_cap is not None:
        return {c: int(uniform_cap) for c in codes}
    df = pd.read_csv(RESULTS / "pose_dataset_set5.csv")
    return df[df["pose_id"] > 0].groupby("code").size().to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vina-binary", required=True,
                    help="path to the PATCHED vina (reports v1.2.7-mod)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--codes", default=None,
                    help="comma separated subset, for smoke tests")
    ap.add_argument("--working-pool", type=int, default=WORKING_POOL,
                    help="how many candidates to draw from each dump")
    ap.add_argument("--cap", type=int, default=None,
                    help="uniform decoy cap per complex; omit to match set 5")
    ap.add_argument("--suffix", default="",
                    help="suffix for the output files, e.g. _v2")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    vina_bin = Path(args.vina_binary).resolve()
    if not vina_bin.exists():
        raise SystemExit(f"no such binary: {vina_bin}")

    version = subprocess.run([str(vina_bin), "--version"],
                             capture_output=True, text=True).stdout.strip()
    say(f"vina binary : {vina_bin}")
    say(f"version     : {version}")
    if "mod" not in version:
        say("  WARNING: this binary does not report a modified version string, "
            "so it is probably the stock build and will dump nothing")

    with open(DATA / "templates.pkl", "rb") as fh:
        templates = pickle.load(fh)
    residue_types = template.build_residue_types(template.collect_resnames())

    all_codes = sorted(templates)
    targets = target_counts(all_codes, args.cap)
    # Set 6 covers exactly the complexes set 5 covers, so the side-by-side
    # comparison is not confounded by a different complex list.  1YV3 is absent
    # from both: its receptor carries a vanadate ion and AutoDock has no V atom
    # type, so no vina binary will read the receptor file.
    codes = sorted(c for c in all_codes if c in targets)
    if args.codes:
        codes = [c for c in args.codes.split(",") if c in templates]
    if args.limit:
        codes = codes[:args.limit]

    say(f"set 6: patched-vina search intermediates, {len(codes)} complexes, "
        f"seed {SEED}, exhaustiveness {EXHAUSTIVENESS}, "
        f"working pool {args.working_pool}, "
        f"cap {args.cap if args.cap else 'from set 5'}")
    say()

    rng = np.random.default_rng(SUBSAMPLE_SEED)

    pool = {}
    stat_rows = []
    failures = []
    t_start = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n, code in enumerate(codes, 1):
            t = templates[code]
            rec = template.build_receptor(code, residue_types)

            rec_pdbqt = tmp / f"{code}_rec.pdbqt"
            ref = tmp / f"{code}_ref.pdbqt"
            try:
                obabel(DATA / "RECEPTOR" / f"{code}_receptor.pdb", rec_pdbqt,
                       ["-xr"])
                obabel(DATA / "PREP" / f"{code}_ligand.pdb", ref,
                       ["--partialcharge", "gasteiger"])
            except subprocess.CalledProcessError as exc:
                say(f"  {code}: conversion failed, skipped ({exc})")
                failures.append((code, "conversion"))
                continue

            centre, size = autobox_from_crystal(t["X0"])
            dump_path = tmp / f"{code}_dump.txt"
            out_pdbqt = tmp / f"{code}_out.pdbqt"
            try:
                run_patched_vina(vina_bin, dump_path, rec_pdbqt, ref,
                                 out_pdbqt, centre, size)
            except subprocess.CalledProcessError as exc:
                say(f"  {code}: vina failed "
                    f"({exc.stderr[:160] if exc.stderr else exc})")
                failures.append((code, "vina"))
                continue

            if not dump_path.exists():
                say(f"  {code}: no dump file written, skipped")
                failures.append((code, "no dump"))
                continue

            drawn, n_candidates, energies = read_dump(
                dump_path, list(t["names"]), args.working_pool, rng)
            dump_path.unlink()

            far = []
            n_near = 0
            for X, energy, step in drawn:
                r = pose.symm_rmsd(t, X, t["X0"])
                if r < DECOY_MIN_RMSD:
                    n_near += 1
                    continue
                far.append((X, energy, step, float(r)))

            limit = targets[code]
            kept = dedupe(t, [(X, e, s) for X, e, s, _ in far],
                          DEDUPE_RMSD, limit)
            kept_ids = {id(X) for X, _, _ in kept}
            rmsd_of = {id(X): r for X, _, _, r in far}

            rows = []
            F_inter0, F_intra0 = score_pose(t["X0"], t, rec)
            rows.append({"pose_id": 0, "rmsd": 0.0, "X": t["X0"],
                         "inter": F_inter0, "intra": F_intra0,
                         "search_energy": np.nan, "mc_step": -1})

            pid = 1
            for X, energy, step in kept:
                F_inter, F_intra = score_pose(X, t, rec)
                rows.append({"pose_id": pid, "rmsd": rmsd_of[id(X)], "X": X,
                             "inter": F_inter, "intra": F_intra,
                             "search_energy": float(energy),
                             "mc_step": int(step)})
                pid += 1

            pool[code] = rows
            stat_rows.append({
                "code": code,
                "candidates_dumped": n_candidates,
                "frac_search_energy_negative": float((energies < 0).mean()),
                "median_search_energy": float(np.median(energies)),
                "drawn": len(drawn),
                "dropped_within_2A": n_near,
                "target_from_set5": limit,
                "decoys_kept": pid - 1,
            })

            el = time.time() - t_start
            say(f"  [{n:3d}/{len(codes)}] {code}  candidates {n_candidates:7d}  "
                f"drawn {len(drawn):4d}  within 2A dropped {n_near:3d}  "
                f"target {limit:3d}  kept {pid - 1:3d}  "
                f"elapsed {el/60:5.1f}m  eta {el/n*(len(codes)-n)/60:5.1f}m")

    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f"set6-vina-intermediates{args.suffix}.pkl", "wb") as fh:
        pickle.dump(pool, fh)

    rows = []
    for code, poses in pool.items():
        for p in poses:
            r = {"code": code, "pose_id": p["pose_id"], "rmsd": p["rmsd"],
                 "search_energy": p["search_energy"], "mc_step": p["mc_step"]}
            for name in TERMS:
                r["inter_" + name] = p["inter"][name]
                r["intra_" + name] = p["intra"][name]
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"pose_dataset_set6{args.suffix}.csv", index=False)

    S = pd.DataFrame(stat_rows)
    S.to_csv(RESULTS / f"set6_build_stats{args.suffix}.csv", index=False)

    say()
    say(f"  complexes with poses : {len(pool)}")
    say(f"  failures             : {failures}")
    say(f"  rows written         : {len(df)}  -> pose_dataset_set6{args.suffix}.csv")
    if len(S):
        say(f"  candidates dumped    : {int(S['candidates_dumped'].sum())} total, "
            f"median {int(S['candidates_dumped'].median())} per complex")
        say(f"  decoys kept          : {int(S['decoys_kept'].sum())} "
            f"(set 5 target was {int(S['target_from_set5'].sum())})")


if __name__ == "__main__":
    main()
