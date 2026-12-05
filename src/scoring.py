"""AutoDock Vina scoring function, pose optimisation, and decoy datasets.

Trott O, Olson AJ. *AutoDock Vina: improving the speed and accuracy of docking
with a new scoring function, efficient optimization and multithreading.*
J Comput Chem 2010;31(2):455-461.

Every term is a function of the SURFACE distance, not the interatomic distance:

    d_ij = r_ij - R_ti - R_tj

and the total is c = c_inter + c_intra, each a weighted sum of five terms over
all eligible pairs within r < 8 A.

Two things the paper does not give:

  * The sixth weight, N_rot (0.0585). It enters as a denominator in Eq. 9 and
    is conformation-independent, so for a fixed ligand it is a constant scale
    factor and cannot reorder poses. It does nothing for pose prediction and is
    deliberately absent here.

  * Radii and atom typing. The paper says only that typing "follows that of
    X-Score" and leaves R_t as a symbol. Values come from Wang, Lai & Wang
    2002 via `atomtypes.py`.

Layout:

    terms           gauss1 / gauss2 / repulsion / hydrophobic / hbond
    reference       term_values, term_values_intra  -- readable, O(n*m) dense
    fast path       prepare + score_fast            -- same numbers, for search
    geometry        moving_rows, pose_to_coords_fast, unpack
    optimisation    make_objective, minimize_pose
    datasets        generate_decoys, collect_raw, relax_all_decoys
    ranking model   feature_matrix, fit_weights, evaluate, ablate
    experiments     self_consistent, saturation_curve

The reference and fast paths are kept separate on purpose: the reference path is
the definition, and `test_fast_path_matches_reference` below is what entitles
the fast path to stand in for it.
"""

import os
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

import atomtypes
import pose
import template


# ---------------------------------------------------------------- terms

TERMS = ("gauss1", "gauss2", "repulsion", "hydrophobic", "hbond")

VINA_WEIGHTS = {
    "gauss1": -0.0356,
    "gauss2": -0.00516,
    "repulsion": 0.840,
    "hydrophobic": -0.0351,
    "hbond": -0.587,
}

CUTOFF = 8.0


def gauss1(d):
    return np.exp(-((d / 0.5) ** 2))


def gauss2(d):
    return np.exp(-(((d - 3.0) / 2.0) ** 2))


def repulsion(d):
    out = np.zeros_like(d)
    mask = d < 0.0
    out[mask] = d[mask] ** 2
    return out


def hydrophobic(d):
    """1 below 0.5 A, 0 above 1.5 A, linear between."""
    return np.clip((1.5 - d) / 1.0, 0.0, 1.0)


def hbond(d):
    """1 below -0.7 A, 0 above 0 A, linear between."""
    return np.clip(-d / 0.7, 0.0, 1.0)


TERM_FUNCS = {
    "gauss1": gauss1,
    "gauss2": gauss2,
    "repulsion": repulsion,
    "hydrophobic": hydrophobic,
    "hbond": hbond,
}

# Which terms are gated on an atom-type pair rather than applying to every pair.
TYPE_GATED = {"hydrophobic": "phobic", "hbond": "hbond"}


def type_flags(types):
    """(hydrophobic, donor, acceptor) boolean arrays for a list of X-Score types."""
    return (np.array([atomtypes.is_hydrophobic(t) for t in types]),
            np.array([atomtypes.is_donor(t) for t in types]),
            np.array([atomtypes.is_acceptor(t) for t in types]))


# ------------------------------------------------- reference implementation

def term_values(X_lig, types_lig, radii_lig, X_rec, types_rec, radii_rec,
                cutoff=CUTOFF):
    """c_inter: the five term sums over ligand-receptor pairs within `cutoff`.

    Dense and readable. For the search inner loop use prepare + score_fast.
    """
    radii_lig = np.asarray(radii_lig, dtype=float)
    radii_rec = np.asarray(radii_rec, dtype=float)

    lig_phobic, lig_donor, lig_acceptor = type_flags(types_lig)
    rec_phobic, rec_donor, rec_acceptor = type_flags(types_rec)

    r = cdist(X_lig, X_rec)
    d = r - radii_lig[:, None] - radii_rec[None, :]
    within = r < cutoff

    phobic_pair = lig_phobic[:, None] & rec_phobic[None, :]
    hbond_pair = ((lig_donor[:, None] & rec_acceptor[None, :]) |
                  (lig_acceptor[:, None] & rec_donor[None, :]))

    return {
        "gauss1": float(gauss1(d)[within].sum()),
        "gauss2": float(gauss2(d)[within].sum()),
        "repulsion": float(repulsion(d)[within].sum()),
        "hydrophobic": float(hydrophobic(d)[within & phobic_pair].sum()),
        "hbond": float(hbond(d)[within & hbond_pair].sum()),
    }


def term_values_intra(X_lig, types_lig, radii_lig, mask, cutoff=CUTOFF):
    """c_intra: the same five terms over eligible intramolecular pairs.

    `mask` is the template's strictly upper-triangular `intra_mask`: pairs in
    different rigid fragments and more than 3 bonds apart, so each pair is
    counted once and 1-2 / 1-3 / 1-4 neighbours are excluded.
    """
    radii_lig = np.asarray(radii_lig, dtype=float)
    phobic, donor, acceptor = type_flags(types_lig)

    r = cdist(X_lig, X_lig)
    d = r - radii_lig[:, None] - radii_lig[None, :]
    eligible = mask & (r < cutoff)

    phobic_pair = phobic[:, None] & phobic[None, :]
    hbond_pair = ((donor[:, None] & acceptor[None, :]) |
                  (acceptor[:, None] & donor[None, :]))

    return {
        "gauss1": float(gauss1(d)[eligible].sum()),
        "gauss2": float(gauss2(d)[eligible].sum()),
        "repulsion": float(repulsion(d)[eligible].sum()),
        "hydrophobic": float(hydrophobic(d)[eligible & phobic_pair].sum()),
        "hbond": float(hbond(d)[eligible & hbond_pair].sum()),
    }


def all_terms(t, X_lig, rec):
    """(F_inter, F_intra) for one pose."""
    return (term_values(X_lig, t["types"], t["radii"],
                        rec["X"], rec["types"], rec["radii"]),
            term_values_intra(X_lig, t["types"], t["radii"], t["intra_mask"]))


def score_from_terms(F, weights):
    return float(sum(weights[name] * F[name] for name in weights))


def total_score(F_inter, F_intra, weights):
    return float(sum(weights[name] * (F_inter[name] + F_intra[name])
                     for name in weights))


# ------------------------------------------------------------- fast path

def prepare(t, rec):
    """Precompute everything about a (ligand, receptor) pair that a pose cannot change.

    Atom types, radii sums and the type-pair masks are fixed by the template and
    the receptor, so they are hoisted out of the optimiser's inner loop. Only
    the distances depend on the pose.
    """
    lig_phobic, lig_donor, lig_acceptor = type_flags(t["types"])
    rec_phobic, rec_donor, rec_acceptor = type_flags(rec["types"])

    rec_radii = np.asarray(rec["radii"], dtype=float)
    lig_radii = np.asarray(t["radii"], dtype=float)

    return {
        "rec_X": rec["X"],
        "radii_sum": lig_radii[:, None] + rec_radii[None, :],
        "radii_sum_intra": lig_radii[:, None] + lig_radii[None, :],
        "phobic_pair": lig_phobic[:, None] & rec_phobic[None, :],
        "hbond_pair": ((lig_donor[:, None] & rec_acceptor[None, :]) |
                       (lig_acceptor[:, None] & rec_donor[None, :])),
        "intra_phobic": lig_phobic[:, None] & lig_phobic[None, :],
        "intra_hbond": ((lig_donor[:, None] & lig_acceptor[None, :]) |
                        (lig_acceptor[:, None] & lig_donor[None, :])),
        "intra_mask": t["intra_mask"],
    }


def _accumulate(d, flags, weights, active):
    total = 0.0
    for name in active:
        gate = TYPE_GATED.get(name)
        values = d[flags[gate]] if gate else d
        total += weights[name] * TERM_FUNCS[name](values).sum()
    return total


def score_fast(P, X, weights, active=TERMS, use_intra=True, cutoff=CUTOFF):
    """Weighted total score for pose coordinates X. Matches term_values exactly.

    Flattens to the pairs within the cutoff before evaluating any term, so the
    work scales with the number of contacts rather than with n_lig * n_rec.
    """
    r = cdist(X, P["rec_X"])
    within = r < cutoff
    d = r[within] - P["radii_sum"][within]
    total = _accumulate(d, {"phobic": P["phobic_pair"][within],
                            "hbond": P["hbond_pair"][within]},
                        weights, active)

    if use_intra:
        r = cdist(X, X)
        eligible = P["intra_mask"] & (r < cutoff)
        d = r[eligible] - P["radii_sum_intra"][eligible]
        total += _accumulate(d, {"phobic": P["intra_phobic"][eligible],
                                 "hbond": P["intra_hbond"][eligible]},
                             weights, active)

    return total


def terms_fast(P, X, use_intra=True, cutoff=CUTOFF):
    """Unweighted term dict from the fast path, for building feature rows."""
    r = cdist(X, P["rec_X"])
    within = r < cutoff
    d = r[within] - P["radii_sum"][within]
    F = {name: float(TERM_FUNCS[name](
             d[{"phobic": P["phobic_pair"][within],
                "hbond": P["hbond_pair"][within]}[TYPE_GATED[name]]]
             if name in TYPE_GATED else d).sum())
         for name in TERMS}
    if not use_intra:
        return F

    r = cdist(X, X)
    eligible = P["intra_mask"] & (r < cutoff)
    d = r[eligible] - P["radii_sum_intra"][eligible]
    for name in TERMS:
        gate = TYPE_GATED.get(name)
        values = d[{"phobic": P["intra_phobic"][eligible],
                    "hbond": P["intra_hbond"][eligible]}[gate]] if gate else d
        F[name] += float(TERM_FUNCS[name](values).sum())
    return F


def prune_receptor(rec, poses_X, margin=12.0):
    """Drop receptor atoms outside the bounding box of `poses_X` plus `margin`.

    A pose can only be scored against atoms it can reach, and the 8 A cutoff
    means a 12 A margin on the box of all poses considered is strictly safe.
    Keeps every key the receptor had, so a pruned receptor is still inspectable.
    """
    all_X = np.vstack(poses_X)
    lo = all_X.min(axis=0) - margin
    hi = all_X.max(axis=0) + margin

    keep = np.ones(len(rec["X"]), dtype=bool)
    for axis in range(3):
        keep &= (rec["X"][:, axis] >= lo[axis]) & (rec["X"][:, axis] <= hi[axis])
    idx = np.where(keep)[0]

    out = {"X": rec["X"][idx],
           "types": [rec["types"][i] for i in idx],
           "radii": np.asarray(rec["radii"], dtype=float)[idx]}
    for key in ("names", "elements", "resname", "chain", "resseq"):
        if key in rec:
            out[key] = [rec[key][i] for i in idx]
    if "code" in rec:
        out["code"] = rec["code"]
    return out


# -------------------------------------------------------------- geometry

def moving_rows(t):
    """Row indices moved by each rotatable bond, in `t["rotatable"]` order.

    pose.pose_to_coords looks these up by atom name on every call. The search
    calls it tens of thousands of times, so resolve them once.
    """
    return [np.array([t["name_to_row"][n] for n in t["moving"][pair]])
            for pair in t["rotatable"]]


def pose_to_coords_fast(t, rows_list, T, q, dtau):
    """Same as pose.pose_to_coords, with names pre-resolved to rows.

    Identical output to the reference (verified to 0.0 max abs difference);
    the only change is indexing by integer rows and rotating each bond's
    moving set in one batched call.
    """
    X = t["X0"].copy()
    name_to_row = t["name_to_row"]

    for i in range(len(t["rotatable"])):
        quad = t["torsion_atoms"][t["rotatable"][i]]
        p_prox = X[name_to_row[quad[1]]].copy()
        p_dist = X[name_to_row[quad[2]]]

        axis = p_dist - p_prox
        axis = axis / np.linalg.norm(axis)
        rot = Rotation.from_rotvec(axis * dtau[i])

        rows = rows_list[i]
        X[rows] = p_prox + rot.apply(X[rows] - p_prox)

    # Pivot on the root atom: the root fragment never moves under torsions, so
    # this pivot is invariant in dtau and T stays a pure root displacement.
    pivot = X[name_to_row[t["root_atom"]]].copy()
    return Rotation.from_quat(q).apply(X - pivot) + pivot + T


def unpack(p, n_tors):
    """Flat optimiser vector -> (T, quaternion, dtau).

    Rotation is carried as a rotation vector, not a quaternion: 3 unconstrained
    numbers instead of 4 on the unit sphere, so the optimiser cannot wander off
    the manifold and no renormalisation is needed.
    """
    T = p[0:3]
    rotvec = p[3:6]
    dtau = p[6:6 + n_tors]
    return T, Rotation.from_rotvec(rotvec).as_quat(), dtau


def pack(T, rotvec, dtau):
    return np.concatenate([T, rotvec, dtau])


def identity_p(t):
    return np.zeros(6 + len(t["rotatable"]))


# ---------------------------------------------------------- optimisation

def make_objective(t, P, rows_list, weights, active=TERMS, use_intra=True):
    n_tors = len(t["rotatable"])

    def f(p):
        T, q, dtau = unpack(p, n_tors)
        X = pose_to_coords_fast(t, rows_list, T, q, dtau)
        return score_fast(P, X, weights, active, use_intra)

    return f


def minimize_pose(t, P, rows_list, p0, weights, active=TERMS, use_intra=True,
                  box=6.0, maxfev=400):
    """Local minimisation of the score from pose vector `p0`.

    Powell: the objective has no analytic gradient and a finite-difference one
    is noisy near the repulsion kink at d = 0.

    `box` bounds the translation to +/- box A of the starting point's frame.
    Without it a decoy can be walked clean out of the site, which turns a local
    relaxation into a crude global search and destroys the RMSD label the decoy
    was generated to carry.
    """
    f = make_objective(t, P, rows_list, weights, active, use_intra)
    n = len(p0)
    bounds = [(-box, box)] * 3 + [(None, None)] * (n - 3)

    p0 = p0.copy()
    p0[0:3] = np.clip(p0[0:3], -box, box)

    result = minimize(f, p0, method="Powell", bounds=bounds,
                      options={"maxfev": maxfev, "xtol": 1e-2, "ftol": 1e-2})
    return result.x, result.fun


def minimize_pose_path(t, P, rows_list, p0, weights, active=TERMS,
                       use_intra=True, box=6.0, maxfev=400, every=50):
    """minimize_pose, but also return the poses visited on the way down.

    A decoy set made only of converged minima describes the *answers* a search
    can return. It says nothing about the far larger number of poses a search
    actually evaluates, which are mid-trajectory and not converged. Recording
    every `every`-th objective evaluation samples that distribution for the
    cost of a few extra term evaluations -- the minimisation itself is unchanged
    because the wrapper only observes.

    Returns (p_final, fun, snapshots) where snapshots is [(n_eval, p), ...],
    excluding the starting point (already recorded as the decoy) and the
    endpoint (returned separately).
    """
    base = make_objective(t, P, rows_list, weights, active, use_intra)
    snapshots = []
    calls = [0]

    def f(p):
        calls[0] += 1
        if every and calls[0] % every == 0:
            snapshots.append((calls[0], p.copy()))
        return base(p)

    n = len(p0)
    bounds = [(-box, box)] * 3 + [(None, None)] * (n - 3)
    p0 = p0.copy()
    p0[0:3] = np.clip(p0[0:3], -box, box)

    result = minimize(f, p0, method="Powell", bounds=bounds,
                      options={"maxfev": maxfev, "xtol": 1e-2, "ftol": 1e-2})
    return result.x, result.fun, snapshots


# ------------------------------------------------------------- datasets

# (lo, hi, count) RMSD windows. BINS_RAW oversamples near-native poses for the
# unminimised dataset; BINS_RELAX shifts the budget to 3-8 A because local
# minimisation pulls a large share of near-native decoys below 2 A, where they
# stop being decoys.
BINS_RAW = [(0.0, 1.0, 30), (1.0, 2.0, 30), (2.0, 3.0, 30),
            (3.0, 5.0, 30), (5.0, 8.0, 20), (8.0, 99.0, 10)]

BINS_RELAX = [(0.0, 1.0, 3), (1.0, 2.0, 3), (2.0, 3.0, 8),
              (3.0, 5.0, 15), (5.0, 8.0, 15), (8.0, 99.0, 6)]


def random_pose_vector(rng, n_tors, scale):
    """One random (T, rotvec, dtau) at a given perturbation scale."""
    T = rng.normal(0.0, scale, 3)
    axis = rng.normal(0.0, 1.0, 3)
    axis = axis / np.linalg.norm(axis)
    rotvec = axis * rng.normal(0.0, scale * 0.4)
    dtau = rng.normal(0.0, scale * 0.6, n_tors)
    return T, rotvec, dtau


def generate_decoys(t, rng, bins=BINS_RELAX, max_tries=20000):
    """Perturb the crystal pose until every RMSD window is filled.

    Rejection sampling with a log-uniform perturbation scale, because RMSD is a
    non-monotone function of the DOF perturbation and differs by orders of
    magnitude between a rigid 11-atom ligand and a 15-torsion one. Sampling the
    scale instead of the RMSD gives every window a chance regardless of ligand.

    Returns (poses, unfilled, tries); each pose carries its rmsd, coordinates,
    and the vector `p` that produced it, so it can be used as a minimiser start.
    """
    n_tors = len(t["rotatable"])
    X0 = t["X0"]
    wanted = {(lo, hi): n for lo, hi, n in bins}

    poses = []
    tries = 0
    while tries < max_tries and sum(wanted.values()) > 0:
        tries += 1
        scale = 10.0 ** rng.uniform(-1.3, 0.8)
        T, rotvec, dtau = random_pose_vector(rng, n_tors, scale)
        q = Rotation.from_rotvec(rotvec).as_quat()
        X = pose.pose_to_coords(t, T, q, dtau)
        rmsd = pose.symm_rmsd(t, X, X0)

        for lo, hi in wanted:
            if lo <= rmsd < hi and wanted[(lo, hi)] > 0:
                wanted[(lo, hi)] -= 1
                poses.append({"rmsd": rmsd, "X": X, "p": pack(T, rotvec, dtau)})
                break

    return poses, wanted, tries


def collect_raw(templates, codes=None, bins=BINS_RELAX, seed=0):
    """Generate the raw (unminimised) decoy starts for every complex.

    Serial and single-rng on purpose. Decoy generation is cheap (~0.05 s per
    complex) while relaxation is not, so this stage stays sequential -- which
    keeps one deterministic random stream over the complexes in sorted order --
    and only the relaxation is parallelised. Splitting it this way means the
    decoy set is a pure function of (bins, seed) and does not depend on how
    many worker processes happened to be available.

    Returns {code: {"entries": [...], "unfilled": int, "tries": int}} where
    entries[0] is always the crystal pose and each entry carries the pose
    vector `p` that produced it, so the same starts can be relaxed under
    several different weight vectors.
    """
    codes = sorted(templates) if codes is None else list(codes)
    rng = np.random.default_rng(seed)

    raw = {}
    for code in codes:
        t = templates[code]
        decoys, unfilled, tries = generate_decoys(t, rng, bins=bins)
        raw[code] = {
            "entries": [{"rmsd": 0.0, "X": t["X0"], "p": identity_p(t)}] + decoys,
            "unfilled": int(sum(unfilled.values())),
            "tries": tries,
        }
    return raw


def relax_one(code, t, rec, entries, weights, relax=True, use_intra=True,
              box=6.0, maxfev=400, snapshot_every=0):
    """Relax and score one complex's poses. Returns a list of dataset rows.

    `rmsd_before` is the decoy's label at generation and `rmsd` its label after
    minimisation (equal when relax=False). Terms are recorded against the
    receptor it was given, which is normally the pruned one -- see the note on
    prune_receptor's margin in `relax_all_decoys`.

    With `snapshot_every` > 0 the poses visited on the way down are recorded
    too, one row per snapshot, distinguished by `n_eval`: the objective
    evaluation count at which it was taken, or -1 for the converged endpoint.
    Any analysis that wants the classic one-row-per-pose dataset filters on
    `n_eval == -1`.
    """
    rows_list = moving_rows(t)
    P = prepare(t, rec)
    n_tors = len(t["rotatable"])

    out = []
    for pose_id, entry in enumerate(entries):
        if not relax:
            visited = [(-1, entry["X"], entry["rmsd"])]
        else:
            if snapshot_every:
                p_min, _, snaps = minimize_pose_path(
                    t, P, rows_list, entry["p"], weights, use_intra=use_intra,
                    box=box, maxfev=maxfev, every=snapshot_every)
            else:
                p_min, _ = minimize_pose(t, P, rows_list, entry["p"], weights,
                                         use_intra=use_intra, box=box,
                                         maxfev=maxfev)
                snaps = []
            visited = []
            for n_eval, p in list(snaps) + [(-1, p_min)]:
                T, q, dtau = unpack(p, n_tors)
                X = pose_to_coords_fast(t, rows_list, T, q, dtau)
                visited.append((n_eval, X, pose.symm_rmsd(t, X, t["X0"])))

        for n_eval, X, rmsd_after in visited:
            F_inter = term_values(X, t["types"], t["radii"],
                                  rec["X"], rec["types"], rec["radii"])
            F_intra = term_values_intra(X, t["types"], t["radii"],
                                        t["intra_mask"])
            row = {"code": code, "pose_id": pose_id, "n_eval": n_eval,
                   "rmsd_before": entry["rmsd"], "rmsd": rmsd_after}
            for name in TERMS:
                row["inter_" + name] = F_inter[name]
                row["intra_" + name] = F_intra[name]
            out.append(row)
    return out


# Worker-process state. Templates and the residue-type table are read-only and
# identical for every task, so they are shipped once per worker at start-up
# rather than pickled with each complex.
_WORKER = {}


def _worker_init(templates, residue_types):
    _WORKER["templates"] = templates
    _WORKER["residue_types"] = residue_types


def _worker_relax(task):
    code, entries, weights, relax, use_intra, snapshot_every = task
    t = _WORKER["templates"][code]
    rec = prune_receptor(
        template.build_receptor(code, _WORKER["residue_types"]),
        [t["X0"]] + [e["X"] for e in entries[1:]])
    return (code,
            relax_one(code, t, rec, entries, weights, relax, use_intra,
                      snapshot_every=snapshot_every),
            len(rec["X"]))


def relax_all_decoys(templates, residue_types, raw, weights=None, relax=True,
                     use_intra=True, n_jobs=None, verbose=True, label="",
                     snapshot_every=0):
    """Relax every pose of every complex under `weights`; return the dataset.

    One row per (complex, pose) with the five inter and five intra term values.

    Taking `raw` as an argument rather than generating decoys internally is the
    point of this function: the self-consistent experiment has to relax *the
    same starting poses* under several weight vectors, otherwise a change in
    the resulting pool could be a change in the starts rather than a change in
    the objective.

    Relaxation of one complex is independent of every other, so the complexes
    are farmed out to a process pool. The result is ordered by code, not by
    completion, so the returned frame does not depend on n_jobs.

    Note on pruning: the receptor is pruned to the bounding box of the raw
    poses plus 12 A. That is strictly lossless for scoring those poses (8 A
    cutoff), but the minimiser may translate a pose by up to `box` = 6 A, and
    6 + 8 > 12. A relaxed pose that has walked to the edge of the box can
    therefore miss a few distant receptor atoms. This matches the behaviour of
    the exploration notebook that produced the original dataset and is kept
    deliberately so the two are comparable.
    """
    import pandas as pd

    weights = VINA_WEIGHTS if weights is None else weights
    codes = sorted(raw)
    tasks = [(code, raw[code]["entries"], weights, relax, use_intra,
              snapshot_every) for code in codes]

    n_jobs = (os.cpu_count() or 1) - 2 if n_jobs is None else n_jobs
    n_jobs = max(1, min(n_jobs, len(tasks)))

    collected = {}
    t_start = time.time()

    def report(n_done, code, n_rec):
        if not verbose:
            return
        elapsed = time.time() - t_start
        eta = elapsed / n_done * (len(tasks) - n_done)
        print(f"    [{n_done:3d}/{len(tasks)}] {code}  {n_rec:5d} rec  "
              f"elapsed {elapsed/60:5.1f}m  eta {eta/60:5.1f}m", flush=True)

    if verbose:
        print(f"  relaxing {len(tasks)} complexes{label} on {n_jobs} worker(s)",
              flush=True)

    if n_jobs == 1:
        _worker_init(templates, residue_types)
        for n_done, task in enumerate(tasks, 1):
            code, rows, n_rec = _worker_relax(task)
            collected[code] = rows
            if n_done % 10 == 0 or n_done == len(tasks):
                report(n_done, code, n_rec)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_jobs, initializer=_worker_init,
                      initargs=(templates, residue_types)) as pool:
            for n_done, (code, rows, n_rec) in enumerate(
                    pool.imap_unordered(_worker_relax, tasks), 1):
                collected[code] = rows
                if n_done % 10 == 0 or n_done == len(tasks):
                    report(n_done, code, n_rec)

    rows = [row for code in codes for row in collected[code]]
    return pd.DataFrame(rows)


def build_pose_dataset(templates, residue_types, codes=None, bins=BINS_RELAX,
                       relax=True, weights=None, seed=0, n_jobs=None,
                       verbose=True):
    """collect_raw + relax_all_decoys in one call.

    With relax=True each pose is locally minimised under `weights` before its
    terms are recorded. This is what makes the ranking task honest: unminimised
    random decoys are trivially separable on repulsion alone, because a random
    perturbation almost always produces clashes a real search would never
    propose.
    """
    raw = collect_raw(templates, codes, bins=bins, seed=seed)
    return relax_all_decoys(templates, residue_types, raw, weights=weights,
                            relax=relax, n_jobs=n_jobs, verbose=verbose)


# --------------------------------------------------------- ranking model

DECOY_MIN_RMSD = 2.0


def feature_matrix(sub, active=TERMS, use_intra=True):
    """(n_poses, n_active) design matrix of term values from dataset rows."""
    cols = []
    for name in active:
        v = sub["inter_" + name].values
        if use_intra:
            v = v + sub["intra_" + name].values
        cols.append(v)
    return np.column_stack(cols)


def build_pairs(df, codes, active=TERMS, use_intra=True,
                decoy_min=DECOY_MIN_RMSD, decoy_max=np.inf):
    """Stack (crystal - decoy) term differences for every complex in `codes`.

    The learning problem is ranking, not regression: there is no target energy,
    only the requirement that the crystal pose score below every decoy. So the
    unit of training data is a pair difference, and the correct label is that
    the difference should be negative.
    """
    diffs = []
    for code in codes:
        sub = df[df["code"] == code]
        crystal = sub[sub["pose_id"] == 0]
        decoys = sub[(sub["rmsd"] >= decoy_min) & (sub["rmsd"] < decoy_max)]
        if len(decoys) == 0 or len(crystal) == 0:
            continue
        Fc = feature_matrix(crystal, active, use_intra)[0]
        Fd = feature_matrix(decoys, active, use_intra)
        diffs.append(Fc[None, :] - Fd)
    return np.vstack(diffs)


def fit_weights(diffs, C=1.0):
    """Fit term weights by logistic regression on pair differences.

    Antisymmetric design: each difference appears as itself with label 0 and
    negated with label 1, which forces the decision boundary through the origin
    and makes the fit invariant to which pose of a pair is listed first. No
    intercept, for the same reason.

    Features are standardised before fitting so the L2 penalty is comparable
    across terms whose raw magnitudes differ by ~3 orders of magnitude
    (gauss2 sums in the thousands, hbond in single digits); the returned
    weights are rescaled back to raw term units.

    NOTE: this objective has no absolute energy scale. It only cares about
    separation, so it inflates whatever term happens to separate crystal from
    decoy, and the result is not comparable to Vina's weights in magnitude --
    only in ratio. See analysis.ipynb.
    """
    from sklearn.linear_model import LogisticRegression

    scale = np.abs(diffs).std(axis=0)
    Z = diffs / scale

    X = np.vstack([Z, -Z])
    y = np.concatenate([np.zeros(len(Z)), np.ones(len(Z))])

    model = LogisticRegression(fit_intercept=False, C=C, max_iter=5000)
    model.fit(X, y)
    return model.coef_[0] / scale


def weight_vector(weights, active=TERMS):
    return np.array([weights[name] for name in active])


def weight_dict(w, active=TERMS):
    return {name: float(w[k]) for k, name in enumerate(active)}


def make_folds(codes, n_folds=5, seed=0):
    """Deterministic complex-level folds. Splitting by complex, not by pose,
    is the only honest split: poses of one complex share a receptor and a
    ligand, so a pose-level split leaks."""
    rng = np.random.default_rng(seed)
    codes = list(rng.permutation(sorted(codes)))
    return [list(f) for f in np.array_split(codes, n_folds)]


def evaluate(df, codes, w, active=TERMS, use_intra=True,
             decoy_min=DECOY_MIN_RMSD):
    """Per-complex ranking outcome under weight vector `w`.

    Poses closer than `decoy_min` to the crystal pose are excluded: a pose at
    0.4 A is not a wrong answer, and counting it as a competitor measures
    nothing. Ties resolve in the crystal pose's favour (rank counts only
    strictly better scores), which is the optimistic convention; exact ties do
    not occur in this data.
    """
    import pandas as pd

    out = []
    for code in codes:
        sub = df[df["code"] == code]
        sub = sub[(sub["pose_id"] == 0) | (sub["rmsd"] >= decoy_min)].copy()

        # The self-consistent pool stacks one block of poses per round, so
        # pose_id 0 -- the crystal pose -- recurs, once per round, each time
        # re-relaxed under that round's weights. Those rows are the native
        # pose (median RMSD ~0.3 A), not decoys. Leaving them in makes the
        # native compete against itself, and it loses, because a later
        # relaxation is by construction a better minimum of the objective
        # being scored. Keep the first and drop the rest.
        is_nat = (sub["pose_id"] == 0).values
        if is_nat.sum() > 1:
            keep = ~is_nat
            keep[np.flatnonzero(is_nat)[0]] = True
            sub = sub[keep]

        sub["score"] = feature_matrix(sub, active, use_intra) @ w

        best = sub.loc[sub["score"].idxmin()]
        crystal_score = sub[sub["pose_id"] == 0]["score"].values[0]
        decoy_scores = sub[sub["pose_id"] != 0]["score"].values

        out.append({
            "code": code,
            "top1_rmsd": float(best["rmsd"]),
            "crystal_rank": int((sub["score"] < crystal_score).sum()) + 1,
            "margin": float(decoy_scores.min() - crystal_score),
            "n_decoys": len(decoy_scores),
        })
    return pd.DataFrame(out)


def cross_validate(df, codes, folds, active=TERMS, use_intra=True,
                   decoy_min=DECOY_MIN_RMSD, train_df=None):
    """Fit on 4 folds, evaluate on the 5th, concatenate. Returns (results, W).

    `train_df` defaults to `df`; pass a filtered frame to train on a subset of
    decoys while still evaluating against all of them.
    """
    import pandas as pd

    train_df = df if train_df is None else train_df
    results, W = [], []
    for i in range(len(folds)):
        test = set(folds[i])
        train = [c for c in codes if c not in test]
        w = fit_weights(build_pairs(train_df, train, active, use_intra, decoy_min))
        W.append(w)
        results.append(evaluate(df, folds[i], w, active, use_intra, decoy_min))
    return pd.concat(results, ignore_index=True), np.array(W)


def summarise(res):
    """Headline metrics for one evaluate/cross_validate result frame."""
    return {
        "rank1": float((res["crystal_rank"] == 1).mean()),
        "top5": float((res["crystal_rank"] <= 5).mean()),
        "top1_under_2A": float((res["top1_rmsd"] < 2.0).mean()),
        "median_rank": float(res["crystal_rank"].median()),
        "median_margin": float(res["margin"].median()),
        "n": len(res),
    }


# Ablation configurations: (label, active terms, use_intra).
#
# "no intra" removes c_intra from SCORING AND RANKING only. The poses in the
# relaxed dataset were minimised with c_intra on, so this does not ablate the
# role c_intra plays during search -- for that the dataset has to be rebuilt
# with use_intra=False in the objective.
CONFIGS = [
    ("all", list(TERMS), True),
    ("no gauss1", [x for x in TERMS if x != "gauss1"], True),
    ("no gauss2", [x for x in TERMS if x != "gauss2"], True),
    ("no repulsion", [x for x in TERMS if x != "repulsion"], True),
    ("no hydrophobic", [x for x in TERMS if x != "hydrophobic"], True),
    ("no hbond", [x for x in TERMS if x != "hbond"], True),
    ("no steric pair", [x for x in TERMS if x not in ("gauss1", "gauss2")], True),
    ("no intra", list(TERMS), False),
]


def ablate(df, codes, folds, configs=CONFIGS, decoy_min=DECOY_MIN_RMSD):
    """Cross-validated ranking outcome for each configuration.

    Each configuration is refit, not just rescored: dropping a term and keeping
    the other weights would measure the term's contribution to a model that no
    longer exists. Refitting asks the question that matters -- how well can the
    function do at all without this term.
    """
    import pandas as pd

    rows, per_complex = [], {}
    for label, active, use_intra in configs:
        res, _ = cross_validate(df, codes, folds, active, use_intra, decoy_min)
        per_complex[label] = res.set_index("code")
        rows.append({"config": label, **summarise(res)})
    return pd.DataFrame(rows).set_index("config"), per_complex


def mcnemar_vs_base(per_complex, base="all", key="crystal_rank"):
    """Paired McNemar test of each configuration against the baseline.

    The complexes are the same in every configuration, so the unpaired
    difference in success rate throws away the pairing. McNemar uses only the
    complexes that changed, which is where the evidence is.
    """
    import pandas as pd
    from statsmodels.stats.contingency_tables import mcnemar

    ok_base = per_complex[base][key].eq(1)
    rows = []
    for label, res in per_complex.items():
        if label == base:
            continue
        ok = res[key].eq(1).reindex(ok_base.index)
        tbl = [[int((ok_base & ok).sum()), int((ok_base & ~ok).sum())],
               [int((~ok_base & ok).sum()), int((~ok_base & ~ok).sum())]]
        rows.append({"config": label,
                     "both": tbl[0][0], "base_only": tbl[0][1],
                     "other_only": tbl[1][0], "neither": tbl[1][1],
                     "p": float(mcnemar(tbl, exact=True).pvalue)})
    return pd.DataFrame(rows).set_index("config")


def wilcoxon_vs_base(per_complex, base="all"):
    """Paired Wilcoxon test on the per-complex margin.

    More sensitive than McNemar on rank-1: a term can shrink every margin
    without flipping any complex across the rank-1 boundary, and that is still
    a real degradation of the scoring function.
    """
    import pandas as pd
    from scipy.stats import wilcoxon

    m_base = per_complex[base]["margin"]
    rows = []
    for label, res in per_complex.items():
        if label == base:
            continue
        m = res["margin"].reindex(m_base.index)
        stat, p = wilcoxon(m_base, m)
        rows.append({"config": label,
                     "median_margin": float(m.median()),
                     "delta": float(m.median() - m_base.median()),
                     "p": float(p)})
    return pd.DataFrame(rows).set_index("config")


def term_contributions(df, codes, templates, weights=None,
                       active=TERMS, use_intra=True, decoy_min=DECOY_MIN_RMSD):
    """Per-complex decomposition of the crystal-vs-best-decoy score gap.

    For each complex, contribution_k = w_k * (F_k[best decoy] - F_k[crystal]).
    These sum to the margin, so a positive contribution is a term that helps
    reject the hardest decoy and a negative one is a term that argues for it.
    """
    import pandas as pd

    weights = VINA_WEIGHTS if weights is None else weights
    w = weight_vector(weights, active)

    rows = []
    for code in codes:
        sub = df[(df["code"] == code) &
                 ((df["pose_id"] == 0) | (df["rmsd"] >= decoy_min))]
        F = feature_matrix(sub, active, use_intra)
        s = F @ w
        nat = sub["pose_id"].values == 0
        best_decoy = int(np.argmin(np.where(nat, np.inf, s)))

        row = {"code": code,
               "n_atoms": len(templates[code]["names"]),
               "n_tors": len(templates[code]["rotatable"])}
        for k, name in enumerate(active):
            row[name] = float(w[k] * (F[best_decoy, k] - F[nat][0, k]))
        rows.append(row)

    C = pd.DataFrame(rows).set_index("code")
    C["margin"] = C[list(active)].sum(axis=1)
    C["decided_by"] = C[list(active)].idxmax(axis=1)
    return C


# ----------------------------------------------------------- experiments

def margins_on(data, folds, W, active=TERMS, use_intra=True,
               decoy_min=DECOY_MIN_RMSD):
    """Per-complex margin (best decoy score - crystal score), fold by fold.

    Each fold's weight vector is normalised to unit length first. Without that
    the margin is not comparable between two fits: the pairwise objective has
    no absolute energy scale, so a fit that happens to come out twice as large
    reports margins twice as wide while ranking every pose identically.
    Normalising measures separation in a fixed metric.

    A complex with no eligible competitor is skipped rather than counted as a
    win. Returns a flat array over complexes, not a per-code Series, because
    the folds carry different weight vectors.
    """
    out = []
    for i in range(len(folds)):
        w = np.asarray(W[i], dtype=float)
        w = w / np.linalg.norm(w)
        for code in folds[i]:
            sub = data[(data["code"] == code) &
                       ((data["pose_id"] == 0) | (data["rmsd"] >= decoy_min))]
            if len(sub) < 2:
                continue
            s = feature_matrix(sub, active, use_intra) @ w
            nat = sub["pose_id"].values == 0
            out.append(float(np.min(s[~nat]) - s[nat][0]))
    return np.array(out)


def rescale(w, active=TERMS, anchor="repulsion", target=None):
    """Scale a fitted weight vector so `anchor` matches Vina's published value.

    The pairwise ranking objective has no absolute energy scale -- multiplying
    every weight by a positive constant leaves every pose ordering unchanged --
    so fitted weights are only meaningful as ratios. Pinning repulsion to 0.840
    puts them in the same units as Table 1 and makes the comparison readable.
    The cost is that the anchor's own fold-to-fold variation is divided out and
    its rescaled standard deviation is exactly zero by construction; report the
    raw standard deviation alongside it.
    """
    target = VINA_WEIGHTS[anchor] if target is None else target
    w = np.asarray(w, dtype=float)
    return w * (target / w[list(active).index(anchor)])


def self_consistent(templates, residue_types, pool0, codes, folds, n_iter=5,
                    active=TERMS, use_intra=True, decoy_min=DECOY_MIN_RMSD,
                    bins=BINS_RELAX, n_jobs=None, verbose=True):
    """Alternate between fitting weights and generating decoys under them.

    The ranking result on a fixed pool is optimistic in a specific way: those
    decoys sit in Vina's local minima, not in the fitted model's. A model is
    only self-consistent if it still ranks the crystal pose first against the
    decoys *its own* objective produces. Each round

        1. generates a fresh decoy set (seed = iteration + 1) and relaxes it
           under the current weights,
        2. ACCUMULATES it into the pool rather than replacing it,
        3. refits the weights on the whole accumulated pool, held out by fold,
        4. scores those weights on the frozen pool0 (`rank1`, `eval_margin`)
           and on the accumulated pool (`pool_margin`).

    The accumulation is the point and it is what makes the result hard to read:
    by the last round the pool is `n_iter + 1` times its original size, so the
    crystal pose faces several hundred competitors instead of ~32. Any drop in
    performance on it therefore mixes two causes -- the decoys are harder, and
    there are simply more of them. `saturation_curve` is the control that
    separates the two, and nothing about the pooled numbers should be read
    before that curve is.

    Weights are passed to the relaxation RAW, not rescaled. A uniform positive
    scale cannot reorder poses, but Powell's xtol/ftol are absolute, so scaling
    the objective does change where the minimiser stops. The rescaled weights
    in the returned history are for reporting only.

    Returns (history DataFrame, final per-fold weight array, final pool).
    """
    import pandas as pd

    pool = pool0
    w_cur = dict(VINA_WEIGHTS)
    rows, W = [], None

    for it in range(n_iter):
        raw = collect_raw(templates, codes, bins=bins, seed=it + 1)
        new = relax_all_decoys(templates, residue_types, raw, w_cur,
                               use_intra=use_intra, n_jobs=n_jobs,
                               verbose=verbose, label=f" (self-consistent it{it})")
        pool = pd.concat([pool, new], ignore_index=True)

        W = np.array([fit_weights(build_pairs(
            pool, [c for c in codes if c not in set(folds[i])],
            active, use_intra, decoy_min)) for i in range(len(folds))])
        w_cur = weight_dict(W.mean(axis=0), active)

        r = pd.concat([evaluate(pool0, list(folds[i]), W[i], active, use_intra,
                                decoy_min) for i in range(len(folds))],
                      ignore_index=True)
        m_eval = margins_on(pool0, folds, W, active, use_intra, decoy_min)
        m_pool = margins_on(pool, folds, W, active, use_intra, decoy_min)

        competitors = pool[(pool["pose_id"] != 0) &
                           (pool["rmsd"] >= decoy_min)].groupby("code").size()

        row = {"iter": it,
               "rank1": float((r["crystal_rank"] == 1).mean()),
               "eval_margin": float(np.median(m_eval)),
               "pool_margin": float(np.median(m_pool)),
               "pool_rows": int(len(pool)),
               "pool_med_competitors": float(competitors.median()),
               **weight_dict(rescale(W.mean(axis=0), active), active)}
        rows.append(row)
        if verbose:
            print("  " + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in row.items()), flush=True)

    return pd.DataFrame(rows), W, pool


SATURATION_NS = (10, 25, 50, 100, 200, 300)


def saturation_curve(df, codes, weight_sets, ns=SATURATION_NS, n_reps=10,
                     active=TERMS, use_intra=True, decoy_min=DECOY_MIN_RMSD,
                     seed=0):
    """Crystal-wins rate as a function of how many decoys each complex faces.

    Rank-1 on a fixed pool conflates two things. A pool can beat the crystal
    pose because its decoys are *better* decoys, or merely because there are
    *more* of them -- with enough random draws some decoy eventually gets
    lucky. Subsampling a single large pool at increasing sizes isolates the
    second effect: the decoys are drawn from one fixed distribution, so any
    fall in the curve is the count alone.

    `weight_sets` is {label: weight vector}; every label is evaluated against
    the same subsamples, so the two curves are paired rep for rep.

    A complex with fewer than n eligible decoys contributes all of them, and
    `mean_n_used` records what was actually available. Curves flatten partly
    because the pool runs out, so read `mean_n_used` before reading the tail.
    """
    import pandas as pd

    pool = {}
    for code in codes:
        sub = df[df["code"] == code]
        crystal = sub[sub["pose_id"] == 0]
        decoys = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= decoy_min)]
        if len(crystal) == 0 or len(decoys) == 0:
            continue
        pool[code] = (feature_matrix(crystal, active, use_intra)[0],
                      feature_matrix(decoys, active, use_intra))

    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        # One set of subsamples per rep, shared by every weight set.
        reps = [{code: rng.choice(len(F), size=min(n, len(F)), replace=False)
                 for code, (_, F) in pool.items()} for _ in range(n_reps)]
        used = float(np.mean([len(idx) for rep in reps for idx in rep.values()]))

        for label, w in weight_sets.items():
            wins = []
            for rep in reps:
                ok = 0
                for code, (Fc, Fd) in pool.items():
                    sc = float(Fc @ w)
                    sd = Fd[rep[code]] @ w
                    ok += int(sc < sd.min())
                wins.append(ok / len(pool))
            rows.append({"weights": label, "n_requested": n,
                         "mean_n_used": used,
                         "mean_rank1": float(np.mean(wins)),
                         "std_rank1": float(np.std(wins, ddof=1)),
                         "n_complexes": len(pool), "n_reps": n_reps})
    return pd.DataFrame(rows)


def bonferroni(p, n_tests):
    """Bonferroni-adjusted p value, capped at 1."""
    return float(min(1.0, p * n_tests))


# ------------------------------------------------------------- self-tests

def test_fast_path_matches_reference(t, rec, rows_list=None, seed=0, n=5,
                                     weights=None, tol=1e-9):
    """Assert score_fast reproduces term_values + term_values_intra.

    The fast path is what the search actually runs; this is the only thing that
    licenses using it in place of the readable definition.
    """
    weights = VINA_WEIGHTS if weights is None else weights
    rows_list = moving_rows(t) if rows_list is None else rows_list
    P = prepare(t, rec)
    rng = np.random.default_rng(seed)

    worst = 0.0
    for _ in range(n):
        T, rotvec, dtau = random_pose_vector(rng, len(t["rotatable"]), 1.0)
        X = pose_to_coords_fast(t, rows_list, T, Rotation.from_rotvec(rotvec).as_quat(), dtau)

        F_i, F_x = all_terms(t, X, rec)
        reference = total_score(F_i, F_x, weights)
        fast = score_fast(P, X, weights)
        worst = max(worst, abs(reference - fast))

    assert worst < tol, f"fast path diverges by {worst:.3e}"
    return worst


def test_geometry_matches_reference(t, rows_list=None, seed=0, n=5, tol=1e-12):
    """Assert pose_to_coords_fast reproduces pose.pose_to_coords."""
    rows_list = moving_rows(t) if rows_list is None else rows_list
    rng = np.random.default_rng(seed)

    worst = 0.0
    for _ in range(n):
        T, rotvec, dtau = random_pose_vector(rng, len(t["rotatable"]), 1.0)
        q = Rotation.from_rotvec(rotvec).as_quat()
        worst = max(worst, float(np.abs(
            pose.pose_to_coords(t, T, q, dtau)
            - pose_to_coords_fast(t, rows_list, T, q, dtau)).max()))

    assert worst < tol, f"geometry diverges by {worst:.3e}"
    return worst


def test_pruning_is_lossless(t, rec, poses_X=None, margin=12.0, tol=1e-9,
                             weights=None):
    """Assert prune_receptor does not change any score it is used for."""
    weights = VINA_WEIGHTS if weights is None else weights
    poses_X = [t["X0"]] if poses_X is None else poses_X
    pruned = prune_receptor(rec, poses_X, margin=margin)

    worst = 0.0
    for X in poses_X:
        full = score_from_terms(
            term_values(X, t["types"], t["radii"],
                        rec["X"], rec["types"], rec["radii"]), weights)
        cut = score_from_terms(
            term_values(X, t["types"], t["radii"],
                        pruned["X"], pruned["types"], pruned["radii"]), weights)
        worst = max(worst, abs(full - cut))

    assert worst < tol, f"pruning changes the score by {worst:.3e}"
    return worst
