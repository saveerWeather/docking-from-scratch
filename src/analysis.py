"""Interpretability analysis of the Vina scoring function.

Part A -- does each term do the physics it is named for?
    Case selection is mechanical and identical for all five terms: for every
    (native, decoy) pair, does dropping term k flip which pose wins?  Cases
    where dropping it loses the native are "decisive for"; cases where dropping
    it saves the native are "decisive against".  Case *examination* is then
    term-specific, because each term names different physics -- auditing hbond
    against donor-acceptor geometry is checking the term's own claim.

Part B -- what is the real combination rule?
    Everything runs on pairwise differences dF = F_decoy - F_native.  Ranking
    correctly means w . dF > 0, so the ranking problem *is* linear
    classification on difference vectors.  Swapping the linear rule for a tree
    is therefore a clean substitution with nothing reformulated.  Features are
    the control, the rule is the variable:

        Vina's weights -> refit linear -> shallow tree -> GBDT

    Every rung is a comparator, not a scorer, so there are exactly two metrics:
    pairwise accuracy (weighted per complex) and rank-1 (native beats all of
    its decoys).

Run:  python src/analysis.py            # everything
      python src/analysis.py --stage A  # just Part A
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scoring            # noqa: E402
import template           # noqa: E402
import atomtypes          # noqa: E402

DATA = HERE.parent / "data"
RESULTS = HERE.parent / "results"
OUT = RESULTS / "interp"
CACHE = RESULTS / "cache"

TERMS = list(scoring.TERMS)
SEED = 0
N_FOLDS = 5
DECOY_MIN = scoring.DECOY_MIN_RMSD

# Burial proxy: receptor heavy atoms within this of a ligand atom.  Deliberately
# the same cutoff run_analysis.py uses for native_contacts, and deliberately not
# SASA -- a contact count needs no solvent model and no new dependency.
BURIAL_CUTOFF = 5.0

# A hydrogen bond with a donor-acceptor-antecedent angle below this is not a
# hydrogen bond.  90 deg is permissive on purpose: the claim "this geometry
# cannot hydrogen bond" should not rest on a tight threshold.
HBOND_ANGLE_MIN = 90.0

# How many of the largest-contributing atom pairs to audit per deciding case.
TOP_CONTACTS = 3


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- coord pool
# The cached pool stores term values but not coordinates, and the audits need
# geometry.  Regenerate the identical poses (collect_raw + relaxation are both
# deterministic given the seed) and keep the coordinates this time.

_W = {}


def _init(templates, residue_types):
    _W["templates"] = templates
    _W["residue_types"] = residue_types


def _relax_keep_coords(task):
    code, entries, weights = task
    t = _W["templates"][code]
    rec = scoring.prune_receptor(
        template.build_receptor(code, _W["residue_types"]),
        [t["X0"]] + [e["X"] for e in entries[1:]])

    rows_list = scoring.moving_rows(t)
    P = scoring.prepare(t, rec)
    n_tors = len(t["rotatable"])

    out = []
    for pose_id, entry in enumerate(entries):
        p_min, _ = scoring.minimize_pose(t, P, rows_list, entry["p"], weights)
        T, q, dtau = scoring.unpack(p_min, n_tors)
        X = scoring.pose_to_coords_fast(t, rows_list, T, q, dtau)
        import pose as pose_mod
        rmsd = pose_mod.symm_rmsd(t, X, t["X0"])
        F_inter = scoring.term_values(X, t["types"], t["radii"],
                                      rec["X"], rec["types"], rec["radii"])
        F_intra = scoring.term_values_intra(X, t["types"], t["radii"],
                                            t["intra_mask"])
        out.append({"pose_id": pose_id, "rmsd": float(rmsd), "X": X,
                    "inter": F_inter, "intra": F_intra})
    return code, out


def scaled_bins(scale):
    """BINS_RELAX with every window's count multiplied by `scale`.

    The decisive-against cells are single digits at 50 decoys per complex,
    which is too thin to say anything about.  Scaling the windows keeps the
    RMSD distribution of the decoy set fixed and only increases the count.
    """
    return [(lo, hi, int(round(n * scale))) for lo, hi, n in scoring.BINS_RELAX]


def build_coord_pool(templates, residue_types, codes, n_jobs=None, scale=1):
    """{code: [ {pose_id, rmsd, X, inter, intra}, ... ]}, pose 0 = native."""
    import multiprocessing as mp
    import os

    raw = scoring.collect_raw(templates, codes, bins=scaled_bins(scale),
                              seed=SEED)
    tasks = [(c, raw[c]["entries"], scoring.VINA_WEIGHTS) for c in codes]
    n_jobs = (os.cpu_count() or 1) - 2 if n_jobs is None else n_jobs
    n_jobs = max(1, min(n_jobs, len(tasks)))
    say(f"  relaxing {len(tasks)} complexes on {n_jobs} worker(s), keeping coords")

    collected = {}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_jobs, initializer=_init,
                  initargs=(templates, residue_types)) as pool:
        for n, (code, rows) in enumerate(
                pool.imap_unordered(_relax_keep_coords, tasks), 1):
            collected[code] = rows
            if n % 10 == 0 or n == len(tasks):
                el = time.time() - t0
                say(f"    [{n:3d}/{len(tasks)}] {code}  elapsed {el/60:4.1f}m "
                    f"eta {el/n*(len(tasks)-n)/60:4.1f}m")
    return {c: collected[c] for c in codes}


# ------------------------------------------------- uniform-start decoy pool
# The pool above perturbs the crystal pose and rejection-samples until every
# RMSD window is filled, so the decoy set is built with knowledge of where the
# answer is. This one does not: uniform position inside the autobox, uniform
# orientation, uniform torsions, minimised, and whatever RMSDs come out are
# what the search would actually have to rank.

UNIFORM_BOX = 4.0        # A of translation each way, matching Vina's autobox margin
UNIFORM_STARTS = 300     # starts per complex before any filtering
MIN_CONTACTS = 20        # receptor atoms within 5 A; below this the pose is in
                         # open solvent, scores ~0, and loses trivially
CLUSTER_RMSD = 1.0


def _uniform_starts(t, rng, n):
    """n random pose vectors: uniform in the box, orientation and torsions."""
    n_tors = len(t["rotatable"])
    out = []
    for _ in range(n):
        T = rng.uniform(-UNIFORM_BOX, UNIFORM_BOX, 3)
        rotvec = Rotation.random(random_state=int(rng.integers(2**31))).as_rotvec()
        dtau = rng.uniform(-np.pi, np.pi, n_tors)
        out.append(scoring.pack(T, rotvec, dtau))
    return out


def _relax_uniform(task):
    code, n_starts, seed, weights = task
    import pose as pose_mod
    t = _W["templates"][code]
    rec_full = template.build_receptor(code, _W["residue_types"])
    rng = np.random.default_rng(seed)

    starts = _uniform_starts(t, rng, n_starts)
    # Prune against the crystal pose plus the full translation range, so no
    # start can reach receptor atoms that were pruned away.
    span = [t["X0"] + d for d in
            ([0, 0, 0], [UNIFORM_BOX + 6] * 3, [-(UNIFORM_BOX + 6)] * 3)]
    rec = scoring.prune_receptor(rec_full, span)
    rows_list = scoring.moving_rows(t)
    P = scoring.prepare(t, rec)
    n_tors = len(t["rotatable"])

    def record(p, pose_id):
        T, q, dtau = scoring.unpack(p, n_tors)
        X = scoring.pose_to_coords_fast(t, rows_list, T, q, dtau)
        contacts = int((cdist(X, rec["X"]) < BURIAL_CUTOFF).sum())
        return {"pose_id": pose_id, "X": X, "contacts": contacts,
                "rmsd": float(pose_mod.symm_rmsd(t, X, t["X0"])),
                "inter": scoring.term_values(X, t["types"], t["radii"],
                                             rec["X"], rec["types"],
                                             rec["radii"]),
                "intra": scoring.term_values_intra(X, t["types"], t["radii"],
                                                   t["intra_mask"])}

    # pose 0 is the crystal pose relaxed under the same weights
    p_nat, _ = scoring.minimize_pose(t, P, rows_list, scoring.identity_p(t),
                                     weights)
    poses = [record(p_nat, 0)]

    kept, n_solvent, n_near = [], 0, 0
    for p0 in starts:
        p, _ = scoring.minimize_pose(t, P, rows_list, p0, weights)
        r = record(p, 0)
        if r["contacts"] < MIN_CONTACTS:
            n_solvent += 1
            continue
        if r["rmsd"] < DECOY_MIN:
            n_near += 1          # the search found the right answer; not a decoy
            continue
        kept.append(r)

    # Cluster the survivors; cluster size estimates how big each basin is.
    clusters = []
    for r in sorted(kept, key=lambda z: z["rmsd"]):
        for c in clusters:
            if pose_mod.symm_rmsd(t, r["X"], c[0]["X"]) < CLUSTER_RMSD:
                c.append(r)
                break
        else:
            clusters.append([r])
    for pid, c in enumerate(clusters, 1):
        rep = c[0]
        rep["pose_id"] = pid
        rep["basin"] = len(c)
        poses.append(rep)

    return code, poses, {"starts": n_starts, "solvent": n_solvent,
                         "found_native": n_near, "kept": len(kept),
                         "clusters": len(clusters)}


def build_uniform_pool(templates, residue_types, codes, n_jobs=None,
                       n_starts=UNIFORM_STARTS):
    import multiprocessing as mp
    import os

    tasks = [(c, n_starts, SEED + i, scoring.VINA_WEIGHTS)
             for i, c in enumerate(codes)]
    n_jobs = (os.cpu_count() or 1) - 2 if n_jobs is None else n_jobs
    n_jobs = max(1, min(n_jobs, len(tasks)))
    say(f"  uniform-start pool: {n_starts} starts x {len(tasks)} complexes "
        f"on {n_jobs} worker(s)")

    collected, stats = {}, {}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_jobs, initializer=_init,
                  initargs=(templates, residue_types)) as pool:
        for n, (code, poses, st) in enumerate(
                pool.imap_unordered(_relax_uniform, tasks), 1):
            collected[code], stats[code] = poses, st
            if n % 10 == 0 or n == len(tasks):
                el = time.time() - t0
                say(f"    [{n:3d}/{len(tasks)}] {code}  elapsed {el/60:4.1f}m "
                    f"eta {el/n*(len(tasks)-n)/60:4.1f}m")

    S = pd.DataFrame(stats).T
    S.index.name = "code"
    S.to_csv(OUT / "uniform_pool_stats.csv")
    say(f"  per complex (median): {S['clusters'].median():.0f} distinct minima "
        f"kept, {S['solvent'].median():.0f} fell into solvent, "
        f"{S['found_native'].median():.0f} starts found the native")
    return {c: collected[c] for c in codes}


def uniform_pool(templates, residue_types, codes, force=False, n_jobs=None,
                 n_starts=UNIFORM_STARTS):
    path = CACHE / f"uniformpool-{len(codes)}x{n_starts}.pkl"
    if path.exists() and not force:
        say(f"  loading cached uniform pool {path.name}")
        with open(path, "rb") as fh:
            return pickle.load(fh)
    up = build_uniform_pool(templates, residue_types, codes, n_jobs=n_jobs,
                            n_starts=n_starts)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(up, fh)
    return up


def coord_pool(templates, residue_types, codes, force=False, n_jobs=None,
               scale=1):
    # Complex count and decoy scale are both part of the key: a --limit smoke
    # run must not leave a truncated pool behind for the full run to pick up.
    path = CACHE / f"coordpool-{len(codes)}x{scale}.pkl"
    if path.exists() and not force:
        say(f"  loading cached coord pool {path.name}")
        with open(path, "rb") as fh:
            return pickle.load(fh)
    cp = build_coord_pool(templates, residue_types, codes, n_jobs=n_jobs,
                          scale=scale)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(cp, fh)
    return cp


def pool_frame(cp):
    """Flat dataframe of term values from the coord pool."""
    rows = []
    for code, poses in cp.items():
        for p in poses:
            r = {"code": code, "pose_id": p["pose_id"], "rmsd": p["rmsd"]}
            for name in TERMS:
                r["inter_" + name] = p["inter"][name]
                r["intra_" + name] = p["intra"][name]
            rows.append(r)
    return pd.DataFrame(rows)


def check_against_cached_pool(df):
    """The regenerated poses must reproduce the pool the results were built on."""
    cached = sorted(CACHE.glob("pool-*.pkl"))
    if not cached:
        say("  (no cached pool to check against)")
        return
    with open(cached[0], "rb") as fh:
        old = pickle.load(fh)
    if len(old) != len(df):
        say(f"  (coord pool has {len(df)} poses vs the cached {len(old)}; "
            f"scaled run, skipping the reproducibility check)")
        return
    cols = ["inter_" + n for n in TERMS] + ["intra_" + n for n in TERMS]
    key = ["code", "pose_id"]
    m = df[key + cols].merge(old[key + cols], on=key, suffixes=("_new", "_old"))
    worst = max(float(np.abs(m[c + "_new"] - m[c + "_old"]).max()) for c in cols)
    say(f"  reproducibility vs cached pool: {len(m)} poses, "
        f"worst |diff| = {worst:.3e}")
    if worst > 1e-6:
        say("  WARNING: regenerated poses differ from the cached pool")


# ------------------------------------------------------------ pair machinery

def build_pairs(df, codes, decoy_min=DECOY_MIN):
    """dF = F_decoy - F_native for every (native, decoy) pair.

    Sign convention: ranking correctly means w . dF > 0, i.e. the decoy scores
    higher (worse) than the native.
    """
    if "n_eval" in df.columns:
        df = df[df["n_eval"] == -1]
    dF, owner, pose_ids = [], [], []
    for code in codes:
        sub = df[df["code"] == code]
        # The self-consistent pool stacks several rounds, so pose_id 0 recurs.
        # Take the first, matching stage_decoy_ladder.
        nat = sub[sub["pose_id"] == 0].drop_duplicates("code")
        dec = sub[(sub["pose_id"] != 0) & (sub["rmsd"] >= decoy_min)]
        if len(nat) == 0 or len(dec) == 0:
            continue
        Fn = scoring.feature_matrix(nat)[0]
        Fd = scoring.feature_matrix(dec)
        dF.append(Fd - Fn[None, :])
        owner += [code] * len(dec)
        pose_ids += list(dec["pose_id"].values)
    return np.vstack(dF), np.array(owner), np.array(pose_ids)


# ================================================================== PART A

def truth_table(dF, w):
    """The full 2x2 per term, not just the two decisive cells.

    For each pair, each term either votes for the native (its own weighted
    contribution favours the native) or against it.  Crossed with whether the
    full function and the function-without-this-term get the pair right, that
    gives four outcomes.  Two of them are the decisive cells; the other two say
    how often the term votes right or wrong *without mattering*, which is what
    distinguishes a term that is usually right and quiet from one that is often
    wrong but too small to do damage.

    Note the algebra: s_full = s_drop + w_k dF_k, so "the term saved the pair"
    happens exactly when it voted for the native, and "broke it" exactly when
    it voted for the decoy.  The decisive cells are therefore a subset of the
    vote, not an independent axis -- the information is in what fraction of
    each vote turns out to be decisive.
    """
    s_full = dF @ w
    rows = []
    for k, term in enumerate(TERMS):
        keep = np.array([j for j in range(len(TERMS)) if j != k])
        s_drop = dF[:, keep] @ w[keep]
        contrib = dF[:, k] * w[k]
        votes_nat = contrib > 0
        full_ok, drop_ok = s_full > 0, s_drop > 0

        saved = full_ok & ~drop_ok          # votes native, and it mattered
        broke = ~full_ok & drop_ok          # votes decoy, and it mattered
        both_wrong = ~full_ok & ~drop_ok    # wrong with or without this term

        rows.append({
            "term": term,
            "votes_native": int(votes_nat.sum()),
            "votes_decoy": int((~votes_nat).sum()),
            "saved": int(saved.sum()),
            "broke": int(broke.sum()),
            "wrong_either_way": int(both_wrong.sum()),
            # how dangerous is a vote in each direction?
            "frac_native_votes_decisive":
                float(saved.sum() / max(1, votes_nat.sum())),
            "frac_decoy_votes_decisive":
                float(broke.sum() / max(1, (~votes_nat).sum())),
            # how loud is the term when it votes each way?
            "median_abs_contrib_native":
                float(np.median(np.abs(contrib[votes_nat]))
                      if votes_nat.any() else np.nan),
            "median_abs_contrib_decoy":
                float(np.median(np.abs(contrib[~votes_nat]))
                      if (~votes_nat).any() else np.nan),
        })
    T = pd.DataFrame(rows).set_index("term")
    return T, int((s_full <= 0).sum())


def decisive_cases(dF, owner, pose_ids, w):
    """For every pair and every term: does dropping the term flip the winner?

    No refit.  Dropping a term is a projection, not a rescaling, and ranking is
    invariant to positive scaling -- so leave-one-out at Vina's own weights is
    the correct comparison.
    """
    s_full = dF @ w
    rows = []
    for k, term in enumerate(TERMS):
        keep = np.array([j for j in range(len(TERMS)) if j != k])
        s_drop = dF[:, keep] @ w[keep]
        for_mask = (s_full > 0) & (s_drop <= 0)      # term saved the native
        against_mask = (s_full <= 0) & (s_drop > 0)  # term broke the native
        for mask, kind in ((for_mask, "for"), (against_mask, "against")):
            idx = np.where(mask)[0]
            for i in idx:
                rows.append({"term": term, "kind": kind,
                             "code": owner[i], "pose_id": int(pose_ids[i]),
                             "s_full": float(s_full[i]),
                             "s_drop": float(s_drop[i]),
                             **{"d_" + n: float(dF[i, j])
                                for j, n in enumerate(TERMS)}})
    return pd.DataFrame(rows)


def joint_drops(dF, w):
    """All 10 pairwise drops, for terms that are jointly but not singly decisive."""
    s_full = dF @ w
    base = float((s_full > 0).mean())
    rows = []
    for a in range(len(TERMS)):
        for b in range(a + 1, len(TERMS)):
            keep = np.array([j for j in range(len(TERMS)) if j not in (a, b)])
            acc = float((dF[:, keep] @ w[keep] > 0).mean())
            sa = float((dF[:, [j for j in range(len(TERMS)) if j != a]]
                        @ w[[j for j in range(len(TERMS)) if j != a]] > 0).mean())
            sb = float((dF[:, [j for j in range(len(TERMS)) if j != b]]
                        @ w[[j for j in range(len(TERMS)) if j != b]] > 0).mean())
            rows.append({"dropped": f"{TERMS[a]} + {TERMS[b]}",
                         "pair_acc": acc,
                         "drop_a_only": sa, "drop_b_only": sb,
                         "excess_over_worst_single": acc - min(sa, sb)})
    return pd.DataFrame(rows).sort_values("pair_acc"), base


# ------------------------------------------------------------- geometry audit

def receptor_antecedents(rec):
    """Nearest bonded heavy neighbour of each receptor atom, found geometrically.

    build_receptor carries no connectivity, so the antecedent of an acceptor is
    taken as its nearest heavy atom inside covalent range.  For the O and N
    acceptors this is unambiguous.
    """
    X = rec["X"]
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    D[D > 1.9] = np.inf
    nearest = np.argmin(D, axis=1)
    has = np.isfinite(D[np.arange(len(X)), nearest])
    return nearest, has


def ligand_antecedents(t):
    """Nearest bonded heavy neighbour of each ligand atom, from the template."""
    n = len(t["names"])
    row = t["name_to_row"]
    nb = {i: [] for i in range(n)}
    for bond in t["bonds"]:          # frozensets of atom *names*
        pair = tuple(bond)
        if len(pair) != 2:
            continue
        a, b = row.get(pair[0]), row.get(pair[1])
        if a is None or b is None:
            continue
        if t["elements"][a] == "H" or t["elements"][b] == "H":
            continue
        nb[a].append(b)
        nb[b].append(a)
    return nb, {i for i in range(n) if t["elements"][i] != "H"}


def pair_contributions(X_lig, t, rec, term):
    """(i, j, d, value) for every ligand/receptor pair the term acts on."""
    rl = np.asarray(t["radii"], float)
    rr = np.asarray(rec["radii"], float)
    r = cdist(X_lig, rec["X"])
    d = r - rl[:, None] - rr[None, :]
    within = r < scoring.CUTOFF

    lp, ld, la = scoring.type_flags(t["types"])
    rp, rd, ra = scoring.type_flags(rec["types"])
    gate = within
    if term == "hydrophobic":
        gate = within & (lp[:, None] & rp[None, :])
    elif term == "hbond":
        gate = within & ((ld[:, None] & ra[None, :]) |
                         (la[:, None] & rd[None, :]))

    v = scoring.TERM_FUNCS[term](d)
    v = np.where(gate, v, 0.0)
    i, j = np.nonzero(v)
    return i, j, d[i, j], v[i, j]


def angle_at(centre, antecedent, partner):
    u = antecedent - centre
    w = partner - centre
    nu, nw = np.linalg.norm(u), np.linalg.norm(w)
    if nu < 1e-6 or nw < 1e-6:
        return np.nan
    c = float(np.dot(u, w) / (nu * nw))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def audit_case(term, X_lig, t, rec, rec_ante, rec_has_ante, lig_nb, burial_rec):
    """Term-specific examination of the contacts that term is responding to."""
    i, j, d, v = pair_contributions(X_lig, t, rec, term)
    if len(i) == 0:
        return []
    order = np.argsort(-np.abs(v))[:TOP_CONTACTS]
    out = []
    for k in order:
        li, rj = int(i[k]), int(j[k])
        rec_name = f"{rec['resname'][rj]}{rec['resseq'][rj]}:{rec['names'][rj]}"
        row = {"term": term, "lig_atom": t["names"][li],
               "lig_elem": t["elements"][li], "lig_type": t["types"][li],
               "rec_atom": rec_name, "rec_type": rec["types"][rj],
               "d": float(d[k]), "value": float(v[k]),
               "lig_burial": int(burial_rec[li])}

        if term == "hbond":
            # Angle at the acceptor, using its bonded antecedent.  If both
            # partners can accept, report the more strained of the two.
            angles = []
            if atomtypes.is_acceptor(t["types"][li]) and lig_nb.get(li):
                a = min((angle_at(X_lig[li], X_lig[nb], rec["X"][rj])
                         for nb in lig_nb[li]), key=lambda x: x)
                angles.append(a)
            if atomtypes.is_acceptor(rec["types"][rj]) and rec_has_ante[rj]:
                angles.append(angle_at(rec["X"][rj],
                                       rec["X"][rec_ante[rj]], X_lig[li]))
            angles = [a for a in angles if np.isfinite(a)]
            row["angle"] = float(min(angles)) if angles else np.nan
            row["implausible"] = (bool(row["angle"] < HBOND_ANGLE_MIN)
                                  if angles else None)
        out.append(row)
    return out


def part_a(cp, templates, residue_types, codes, w):
    say("\n=== Part A: does each term do its physics? ===")
    df = pool_frame(cp)
    check_against_cached_pool(df)
    dF, owner, pose_ids = build_pairs(df, codes)
    say(f"  {len(dF)} (native, decoy) pairs over {len(set(owner))} complexes")
    say(f"  baseline pairwise accuracy at Vina's weights: "
        f"{(dF @ w > 0).mean():.4f}")

    # ---- A0 the full truth table: votes, and which votes mattered
    T, n_wrong = truth_table(dF, w)
    T.to_csv(OUT / "truth_table.csv")
    say(f"\n  full function gets {n_wrong} of {len(dF)} pairs wrong")
    say("  truth table (votes, and what fraction of each vote was decisive):")
    say(T.to_string())

    # ---- A1 decisive cases, mechanical and identical for all five terms
    D = decisive_cases(dF, owner, pose_ids, w)
    D.to_csv(OUT / "decisive_cases.csv", index=False)
    counts = (D.groupby(["term", "kind"]).size().unstack(fill_value=0)
              .reindex(TERMS).fillna(0).astype(int))
    for col in ("for", "against"):
        if col not in counts:
            counts[col] = 0
    counts = counts[["for", "against"]]
    counts["n_complexes_for"] = [
        D[(D.term == t) & (D.kind == "for")].code.nunique() for t in TERMS]
    counts["n_complexes_against"] = [
        D[(D.term == t) & (D.kind == "against")].code.nunique() for t in TERMS]
    counts.to_csv(OUT / "decisive_counts.csv")
    say("\n  decisive cases (pair level):")
    say(counts.to_string())

    # ---- A2 joint drops
    J, base = joint_drops(dF, w)
    J.to_csv(OUT / "joint_drops.csv", index=False)
    say(f"\n  pairwise drops (baseline {base:.4f}), worst five:")
    say(J.head(5).to_string(index=False))

    # ---- A3 the veto test: did any clashing decoy buy its way past the native?
    s_full = dF @ w
    beat = s_full <= 0                     # decoy outranked the native
    worse_rep = dF[:, TERMS.index("repulsion")] > 0
    bought = beat & worse_rep
    cost_eq_hbond = np.sqrt(abs(scoring.VINA_WEIGHTS["hbond"]) /
                            scoring.VINA_WEIGHTS["repulsion"])
    veto = {
        "n_pairs": int(len(dF)),
        "n_decoys_beating_native": int(beat.sum()),
        "n_that_also_clash_worse": int(bought.sum()),
        "frac_of_winners_that_bought_a_clash":
            float(bought.sum() / max(1, beat.sum())),
        "overlap_costing_one_hbond_A": float(cost_eq_hbond),
    }
    if bought.any():
        idx = np.where(bought)[0]
        extra = dF[idx, TERMS.index("repulsion")] * w[TERMS.index("repulsion")]
        payers = []
        for i in idx:
            contrib = dF[i] * w
            payers.append(TERMS[int(np.argmin(contrib))])
        veto["max_repulsion_penalty_overcome"] = float(extra.max())
        veto["median_repulsion_penalty_overcome"] = float(np.median(extra))
        veto["paid_for_by"] = pd.Series(payers).value_counts().to_dict()
        # How many complexes do the bought clashes actually span? A pair-level
        # count can be one pathological complex many times over.
        veto["n_complexes_that_bought"] = int(pd.Series(owner[idx]).nunique())
        veto["by_complex"] = (pd.Series(owner[idx]).value_counts()
                              .head(10).to_dict())
        veto["worst_cases"] = [
            {"code": owner[i], "pose_id": int(pose_ids[i]),
             "repulsion_penalty": float(dF[i, TERMS.index("repulsion")]
                                        * w[TERMS.index("repulsion")]),
             "net": float(s_full[i])}
            for i in idx[np.argsort(-extra)][:10]]
    with open(OUT / "veto_test.json", "w") as fh:
        json.dump(veto, fh, indent=2)
    say("\n  repulsion: veto or price?")
    say(f"    a {cost_eq_hbond:.2f} A interpenetration costs exactly one hbond")
    say(f"    decoys beating the native: {veto['n_decoys_beating_native']}")
    say(f"    of those, clashing worse than the native: "
        f"{veto['n_that_also_clash_worse']} "
        f"({veto['frac_of_winners_that_bought_a_clash']:.1%})")
    if bought.any():
        say(f"    largest repulsion penalty overcome: "
            f"{veto['max_repulsion_penalty_overcome']:.3f} kcal/mol")
        say(f"    paid for by: {veto['paid_for_by']}")

    # ---- A4 term-specific audit of the deciding contacts
    say("\n  auditing deciding contacts (this reads geometry, slower)...")
    rec_cache = {}
    audits = []
    for (code, kind, term), grp in D.groupby(["code", "kind", "term"]):
        if term == "gauss2":
            continue                      # no physical claim to audit against
        if code not in rec_cache:
            t = templates[code]
            entries_X = [p["X"] for p in cp[code]]
            rec = scoring.prune_receptor(
                template.build_receptor(code, residue_types), entries_X)
            ante, has = receptor_antecedents(rec)
            nb, _ = ligand_antecedents(t)
            rec_cache[code] = (t, rec, ante, has, nb)
        t, rec, ante, has, nb = rec_cache[code]
        by_id = {p["pose_id"]: p["X"] for p in cp[code]}
        for pid in grp["pose_id"].unique():
            # "for" cases: the term rewarded the native, so audit the native's
            # contacts.  "against": the term rewarded the decoy -- audit those.
            X = by_id[0] if kind == "for" else by_id[int(pid)]
            burial = (cdist(X, rec["X"]) < BURIAL_CUTOFF).sum(axis=1)
            for row in audit_case(term, X, t, rec, ante, has, nb, burial):
                row.update({"code": code, "kind": kind, "pose_id": int(pid)})
                audits.append(row)
    A = pd.DataFrame(audits)
    A.to_csv(OUT / "audit_contacts.csv", index=False)
    say(f"  {len(A)} deciding contacts audited")

    # One row per DISTINCT contact, not per pose. For a "for" case the audited
    # pose is always the native, so every decoy pair of a complex returns the
    # same contacts: counting rows would multiply one contact by the number of
    # pairs it happened to decide. Complex counts are reported alongside,
    # because a rate computed over contacts can still be one complex repeated.
    A = A.drop_duplicates(["code", "kind", "term", "lig_atom", "rec_atom"])
    A.to_csv(OUT / "audit_contacts_distinct.csv", index=False)
    say(f"  {len(A)} distinct deciding contacts after de-duplication")

    summary = []
    for term in TERMS:
        if term == "gauss2":
            summary.append({"term": "gauss2", "kind": "-", "n_contacts": 0,
                            "n_complexes": 0,
                            "note": "no physical claim to audit against"})
            continue
        for kind in ("for", "against"):
            s = A[(A.term == term) & (A.kind == kind)]
            if len(s) == 0:
                continue
            row = {"term": term, "kind": kind, "n_contacts": len(s),
                   "n_complexes": int(s["code"].nunique()),
                   "median_d": float(s["d"].median()),
                   "median_burial": float(s["lig_burial"].median())}
            if term == "hbond":
                ang = s["angle"].dropna()
                bad = s[s["angle"] < HBOND_ANGLE_MIN]
                row["median_angle"] = float(ang.median()) if len(ang) else np.nan
                row["n_implausible"] = int(len(bad))
                row["n_complexes_implausible"] = int(bad["code"].nunique())
                row["frac_implausible"] = (
                    float((ang < HBOND_ANGLE_MIN).mean()) if len(ang) else np.nan)
            if term == "hydrophobic":
                exp = s[s["lig_burial"] < 10]
                row["n_exposed"] = int(len(exp))
                row["n_complexes_exposed"] = int(exp["code"].nunique())
                row["frac_solvent_exposed"] = float((s["lig_burial"] < 10).mean())
            summary.append(row)
    S = pd.DataFrame(summary)
    S.to_csv(OUT / "audit_summary.csv", index=False)
    say("\n  audit summary (decisive contacts only):")
    say(S.to_string(index=False))

    full_contact_audit(cp, templates, residue_types, codes)
    return D, A, S


def full_contact_audit(cp, templates, residue_types, codes):
    """Audit EVERY contact each term acts on, in all 85 crystal poses.

    The decisive-case audit has a denominator problem: only a handful of
    contacts ever decide a comparison, and they cluster in a few complexes, so
    a rate computed over them is an anecdote. This asks the same question of
    the whole population instead -- of every pair the hbond term rewards in a
    crystal structure, what fraction could actually hydrogen bond? -- which is
    what "does the term do its physics" really means.

    Crystal poses only: they are the structures where the physics is known to
    be right, so any contact the term scores there that is geometrically
    impossible is unambiguously the term's error, not a bad pose's.
    """
    say("\n  full-population audit over the 85 crystal poses...")
    hb_rows, ph_rows = [], []
    for code in codes:
        t = templates[code]
        X = [p["X"] for p in cp[code] if p["pose_id"] == 0][0]
        rec = scoring.prune_receptor(
            template.build_receptor(code, residue_types),
            [p["X"] for p in cp[code]])
        ante, has = receptor_antecedents(rec)
        nb, _ = ligand_antecedents(t)
        burial = (cdist(X, rec["X"]) < BURIAL_CUTOFF).sum(axis=1)

        i, j, d, v = pair_contributions(X, t, rec, "hbond")
        for k in range(len(i)):
            li, rj = int(i[k]), int(j[k])
            angles = []
            if atomtypes.is_acceptor(t["types"][li]) and nb.get(li):
                angles += [angle_at(X[li], X[q], rec["X"][rj]) for q in nb[li]]
            if atomtypes.is_acceptor(rec["types"][rj]) and has[rj]:
                angles.append(angle_at(rec["X"][rj], rec["X"][ante[rj]], X[li]))
            angles = [a for a in angles if np.isfinite(a)]
            if not angles:
                continue
            hb_rows.append({"code": code, "lig_atom": t["names"][li],
                            "rec_atom": f"{rec['resname'][rj]}"
                                        f"{rec['resseq'][rj]}:{rec['names'][rj]}",
                            "d": float(d[k]), "value": float(v[k]),
                            "angle": float(min(angles))})

        i, j, d, v = pair_contributions(X, t, rec, "hydrophobic")
        for k in range(len(i)):
            li = int(i[k])
            ph_rows.append({"code": code, "lig_atom": t["names"][li],
                            "d": float(d[k]), "value": float(v[k]),
                            "lig_burial": int(burial[li])})

    H = pd.DataFrame(hb_rows)
    Ph = pd.DataFrame(ph_rows)
    H.to_csv(OUT / "audit_all_hbonds.csv", index=False)
    Ph.to_csv(OUT / "audit_all_hydrophobic.csv", index=False)

    bad = H[H["angle"] < HBOND_ANGLE_MIN]
    exp = Ph[Ph["lig_burial"] < 10]
    # Weight by the term value too: a geometrically impossible contact that
    # contributes almost nothing is not the same problem as one at full value.
    rows = [
        {"term": "hbond", "contacts": len(H), "complexes": H.code.nunique(),
         "median_angle": float(H.angle.median()),
         "n_failing": len(bad), "complexes_failing": int(bad.code.nunique()),
         "frac_contacts_failing": float(len(bad) / max(1, len(H))),
         "frac_of_term_value_failing":
             float(bad.value.sum() / max(1e-12, H.value.sum())),
         "frac_complexes_with_any": float(bad.code.nunique() / len(codes))},
        {"term": "hydrophobic", "contacts": len(Ph),
         "complexes": Ph.code.nunique(),
         "median_angle": np.nan,
         "n_failing": len(exp), "complexes_failing": int(exp.code.nunique()),
         "frac_contacts_failing": float(len(exp) / max(1, len(Ph))),
         "frac_of_term_value_failing":
             float(exp.value.sum() / max(1e-12, Ph.value.sum())),
         "frac_complexes_with_any": float(exp.code.nunique() / len(codes))},
    ]
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "audit_full_population.csv", index=False)
    say(A.to_string(index=False))
    return A


# ================================================================== PART B

def complex_weighted_accuracy(correct, owner):
    """Mean over complexes of the within-complex accuracy.

    Decoy counts vary a lot, so pooling over raw pairs would let the crowded
    complexes set the number.
    """
    s = pd.Series(correct).groupby(pd.Series(owner)).mean()
    return float(s.mean())


def rank1(correct, owner):
    """Fraction of complexes whose native beats every one of its decoys."""
    s = pd.Series(correct).groupby(pd.Series(owner)).all()
    return float(s.mean())


def fit_predict(rung, dFtr, dFte, seed=SEED):
    """Train a comparator on the antisymmetrised training pairs, score the test.

    Every rung takes the same five differences.  Only the rule changes.
    Antisymmetry is imposed by training on dF labelled "native better" together
    with -dF labelled the reverse, which forces the boundary through the origin.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier

    if rung == "vina":
        w = scoring.weight_vector(scoring.VINA_WEIGHTS)
        return dFte @ w, None

    scale = np.abs(dFtr).std(axis=0)
    scale[scale == 0] = 1.0
    Ztr, Zte = dFtr / scale, dFte / scale
    X = np.vstack([Ztr, -Ztr])
    y = np.concatenate([np.ones(len(Ztr)), np.zeros(len(Ztr))])

    if rung == "linear":
        m = LogisticRegression(fit_intercept=False, C=1.0, max_iter=5000)
        m.fit(X, y)
        return m.decision_function(Zte), m
    if rung == "tree":
        m = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50,
                                   random_state=seed)
        m.fit(X, y)
        return m.predict_proba(Zte)[:, 1] - 0.5, m
    if rung == "gbdt":
        m = HistGradientBoostingClassifier(max_depth=4, max_iter=300,
                                           learning_rate=0.08,
                                           random_state=seed)
        m.fit(X, y)
        return m.decision_function(Zte), m
    if rung == "gbdt_shuffled":
        rng = np.random.default_rng(seed)
        m = HistGradientBoostingClassifier(max_depth=4, max_iter=300,
                                           learning_rate=0.08,
                                           random_state=seed)
        m.fit(X, rng.permutation(y))
        return m.decision_function(Zte), m
    raise ValueError(rung)


RUNGS = ["vina", "linear", "tree", "gbdt", "gbdt_shuffled"]


def part_b(cp, codes, folds, df=None, tag="minimised"):
    say(f"\n=== Part B [{tag} pool]: what is the real combination rule? ===")
    suf = "" if tag == "minimised" else "_" + tag
    df = pool_frame(cp) if df is None else df
    dF, owner, pose_ids = build_pairs(df, codes)
    say(f"  {len(dF)} pairs, five differences each, {len(folds)} complex folds")
    w0 = scoring.weight_vector(scoring.VINA_WEIGHTS)

    rows, oof = [], {r: np.zeros(len(dF)) for r in RUNGS}
    for rung in RUNGS:
        for fold in folds:
            te = np.isin(owner, fold)
            tr = ~te
            if te.sum() == 0 or tr.sum() == 0:
                continue
            s, _ = fit_predict(rung, dF[tr], dF[te])
            oof[rung][te] = s
        correct = oof[rung] > 0
        rows.append({"rung": rung,
                     "pairwise_acc": complex_weighted_accuracy(correct, owner),
                     "pairwise_acc_pooled": float(correct.mean()),
                     "rank1": rank1(correct, owner)})
        say(f"    {rung:15s} pair acc {rows[-1]['pairwise_acc']:.4f}  "
            f"rank-1 {rows[-1]['rank1']:.4f}")
    L = pd.DataFrame(rows)
    L.to_csv(OUT / f"ladder{suf}.csv", index=False)

    # ---- antisymmetry diagnostic: the augmentation encourages f(dF) = -f(-dF)
    # but cannot enforce it, because trees split at thresholds, not at +-t pairs.
    diag = []
    for rung in RUNGS:
        if rung == "vina":
            diag.append({"rung": rung, "mean_abs_asymmetry": 0.0,
                         "p95_abs_asymmetry": 0.0,
                         "scale_of_scores": float(np.abs(dF @ w0).mean())})
            continue
        s_pos, m = fit_predict(rung, dF, dF)
        s_neg, _ = fit_predict(rung, dF, -dF)
        a = np.abs(s_pos + s_neg)
        diag.append({"rung": rung, "mean_abs_asymmetry": float(a.mean()),
                     "p95_abs_asymmetry": float(np.percentile(a, 95)),
                     "scale_of_scores": float(np.abs(s_pos).mean())})
    AD = pd.DataFrame(diag)
    AD.to_csv(OUT / f"antisymmetry{suf}.csv", index=False)
    say("\n  antisymmetry diagnostic:")
    say(AD.to_string(index=False))

    # ---- distillation: how complicated is the rule, really?
    from sklearn.tree import DecisionTreeRegressor, export_text
    from sklearn.ensemble import HistGradientBoostingClassifier

    scale = np.abs(dF).std(axis=0)
    scale[scale == 0] = 1.0
    Z = dF / scale
    Xaug = np.vstack([Z, -Z])
    yaug = np.concatenate([np.ones(len(Z)), np.zeros(len(Z))])
    teacher = HistGradientBoostingClassifier(max_depth=4, max_iter=300,
                                             learning_rate=0.08,
                                             random_state=SEED)
    teacher.fit(Xaug, yaug)
    target = teacher.decision_function(Xaug)

    drows = []
    best = None
    for depth in range(1, 7):
        st = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=50,
                                   random_state=SEED)
        st.fit(Xaug, target)
        pred = st.predict(Xaug)
        fid = float(1 - np.var(target - pred) / np.var(target))
        agree = float(((pred > 0) == (target > 0)).mean())
        drows.append({"depth": depth, "fidelity_r2": fid, "sign_agreement": agree})
        if depth == 2:
            best = st
    DD = pd.DataFrame(drows)
    DD.to_csv(OUT / f"distillation{suf}.csv", index=False)
    say("\n  distillation of the GBDT into a small tree:")
    say(DD.to_string(index=False))

    rules = export_text(best, feature_names=["d_" + t for t in TERMS])
    (OUT / f"distilled_tree{suf}.txt").write_text(rules)
    say("\n  depth-2 distilled rules (features are standardised differences):")
    say(rules)

    # ---- veto signature, computed for every feature, with no prior
    # A feature is a veto if one of its branches is terminal in substance:
    # inside it the prediction barely moves whatever the other features do.
    # Out-of-fold teacher scores, never in-sample: an in-sample teacher
    # separates everything perfectly and every branch looks like a veto.
    s_oof = oof["gbdt"]
    sd_all = float(np.std(s_oof))
    truth = np.ones(len(dF))     # by construction the native is the better pose

    # Sweep the threshold rather than fixing it at zero: a veto is not "the
    # decoy is slightly worse on this term", it is "the decoy is SO much worse
    # that nothing else can rescue it".  If a term is a veto, then as the
    # threshold rises the branch should become one-sided and the other four
    # features should stop explaining anything inside it.
    vrows = []
    for k, term in enumerate(TERMS):
        for q in (50, 75, 90, 95, 99):
            thr = float(np.percentile(dF[:, k], q))
            mask = dF[:, k] > thr
            if mask.sum() < 30:
                continue
            sub = s_oof[mask]
            st = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20,
                                       random_state=SEED)
            others = np.delete(Z[mask], k, axis=1)
            st.fit(others, sub)
            resid_explained = float(
                1 - np.var(sub - st.predict(others)) / max(np.var(sub), 1e-12))
            vrows.append({
                "feature": term, "pctile": q, "threshold": thr,
                "n": int(mask.sum()),
                "decided_correctly": float((sub > 0).mean()),
                "pred_sd_in_branch": float(np.std(sub)),
                "pred_sd_overall": sd_all,
                "others_can_explain": resid_explained})
    V = pd.DataFrame(vrows)
    V.to_csv(OUT / f"veto_signature{suf}.csv", index=False)
    say("\n  veto signature (branch = decoy worse than this percentile):")
    say(V.to_string(index=False))

    # ---- stability of the discovered ordering
    from sklearn.tree import DecisionTreeClassifier
    rng = np.random.default_rng(SEED)
    ucodes = np.array(sorted(set(owner)))
    roots, shapes = [], []
    for _ in range(200):
        pick = rng.choice(ucodes, size=len(ucodes), replace=True)
        sel = np.concatenate([np.where(owner == c)[0] for c in pick])
        Zb = Z[sel]
        Xb = np.vstack([Zb, -Zb])
        yb = np.concatenate([np.ones(len(Zb)), np.zeros(len(Zb))])
        st = DecisionTreeClassifier(max_depth=1, min_samples_leaf=50,
                                    random_state=SEED)
        st.fit(Xb, yb)
        roots.append(TERMS[int(st.tree_.feature[0])])

        # Depth 2 as well: the ordering claim is about more than the first
        # question, so the second level needs its own stability number.
        st2 = DecisionTreeClassifier(max_depth=2, min_samples_leaf=50,
                                     random_state=SEED)
        st2.fit(Xb, yb)
        tr = st2.tree_
        name = lambda k: (TERMS[int(tr.feature[k])]      # noqa: E731
                          if tr.feature[k] >= 0 else "leaf")
        kids = [k for k in (tr.children_left[0], tr.children_right[0]) if k >= 0]
        shapes.append(f"{name(0)} -> ({', '.join(sorted(name(k) for k in kids))})")

    R = (pd.Series(roots).value_counts(normalize=True)
         .rename("frac_of_bootstraps").to_frame())
    R.to_csv(OUT / f"root_stability{suf}.csv")
    say("\n  root split over 200 bootstraps of the complexes:")
    say(R.to_string())

    R2 = (pd.Series(shapes).value_counts(normalize=True)
          .rename("frac_of_bootstraps").to_frame().head(8))
    R2.index.name = "depth-2 structure"
    R2.to_csv(OUT / f"depth2_stability{suf}.csv")
    say("\n  depth-2 structure over the same 200 bootstraps:")
    say(R2.to_string())

    return L, DD, V, R, dF, owner, oof


# ---------------------------------------------------------------- the figure

def figure_boundary(dF, owner, oof):
    """Vina's exchange rate is a line. Is the learned boundary the same line?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import HistGradientBoostingClassifier

    ig, ih = TERMS.index("gauss1"), TERMS.index("hbond")
    scale = np.abs(dF).std(axis=0)
    scale[scale == 0] = 1.0
    Z = dF / scale
    Xaug = np.vstack([Z, -Z])
    yaug = np.concatenate([np.ones(len(Z)), np.zeros(len(Z))])
    m = HistGradientBoostingClassifier(max_depth=4, max_iter=300,
                                       learning_rate=0.08, random_state=SEED)
    m.fit(Xaug, yaug)

    gl = np.percentile(dF[:, ig], [1, 99])
    hl = np.percentile(dF[:, ih], [1, 99])
    gg, hh = np.meshgrid(np.linspace(*gl, 240), np.linspace(*hl, 240))
    grid = np.zeros((gg.size, len(TERMS)))
    grid[:, ig] = gg.ravel()
    grid[:, ih] = hh.ravel()
    S = m.decision_function(grid / scale).reshape(gg.shape)

    w = scoring.weight_vector(scoring.VINA_WEIGHTS)
    rate = abs(w[ih] / w[ig])

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ok = oof["gbdt"] > 0
    ax.scatter(dF[ok, ig], dF[ok, ih], s=5, c="#B8C4CE", lw=0, alpha=.45,
               label="ranked correctly")
    ax.scatter(dF[~ok, ig], dF[~ok, ih], s=14, c="#C8553D", lw=0, alpha=.85,
               label="ranked wrongly")
    ax.contour(gg, hh, S, levels=[0], colors="#1B3A5C", linewidths=2.2)
    xs = np.linspace(*gl, 2)
    ax.plot(xs, -xs / rate, color="#E08A2E", lw=2.2, ls="--")
    ax.axhline(0, color="#8894A0", lw=.7)
    ax.axvline(0, color="#8894A0", lw=.7)
    ax.set_xlim(*gl)
    ax.set_ylim(*hl)
    ax.set_xlabel(r"$\Delta$gauss1   (decoy $-$ native)")
    ax.set_ylabel(r"$\Delta$hbond   (decoy $-$ native)")
    ax.set_title("One exchange rate, or conditional thresholds?", loc="left",
                 fontsize=12, weight="bold")
    # The grid is a 2-D slice: the other three differences are held at exactly
    # zero, which is not a typical point in the data. Say so on the figure.
    ax.text(0, 1.015, "slice at $\\Delta$gauss2 = $\\Delta$repulsion = "
            "$\\Delta$hydrophobic = 0; points are all pairs",
            transform=ax.transAxes, fontsize=8.5, color="#5A6672")
    ax.plot([], [], color="#E08A2E", lw=2.2, ls="--",
            label=f"Vina: fixed rate ({rate:.1f} contacts / hbond)")
    ax.plot([], [], color="#1B3A5C", lw=2.2, label="GBDT boundary")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_boundary.png", dpi=170)
    say(f"  wrote {OUT / 'fig_boundary.png'}")


# ----------------------------------------------------------------- synthesis

def _md_table(df):
    """Markdown table without pulling in tabulate."""
    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    head = list(df.columns)
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join(["---"] * len(head)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(cell(r[c]) for c in head) + " |")
    return "\n".join(out)


def synthesis(tag="selfconsistent"):
    """Join Part A and Part B into one account of how the function decides.

    Part A says what each term is actually reading; Part B says in what order
    the terms are consulted.  Together they give a qualitative description of
    the scoring function's decision procedure, with the physics failure of
    each term attached at the level where that term acts.
    """
    suf = "" if tag == "minimised" else "_" + tag
    counts = pd.read_csv(OUT / "decisive_counts.csv", index_col=0)
    audit = pd.read_csv(OUT / "audit_summary.csv")
    V = pd.read_csv(OUT / f"veto_signature{suf}.csv")
    R = pd.read_csv(OUT / f"root_stability{suf}.csv", index_col=0)
    with open(OUT / "veto_test.json") as fh:
        veto = json.load(fh)

    # Data-derived ordering: how early does being bad on this term alone
    # already settle the answer?  Lowest percentile at which the term decides
    # every comparison correctly.  A gate settles it at the median; a term
    # that only matters in its own tail settles it late or never.
    order = []
    for term in TERMS:
        s = V[V.feature == term].sort_values("pctile")
        hit = s[s.decided_correctly >= 1.0]
        order.append({
            "term": term,
            "settles_from_pctile": int(hit.pctile.iloc[0]) if len(hit) else 999,
            "decided_at_median": float(s.decided_correctly.iloc[0]) if len(s) else np.nan,
            "root_split_frac": float(R["frac_of_bootstraps"].get(term, 0.0)),
            "decisive_for": int(counts.loc[term, "for"]),
            "decisive_against": int(counts.loc[term, "against"]),
        })
    O = pd.DataFrame(order).sort_values(
        ["settles_from_pctile", "decided_at_median"], ascending=[True, False])
    O.to_csv(OUT / "synthesis_ordering.csv", index=False)

    # What each term is actually reading, from the audits.
    reads = {}
    for term in TERMS:
        a = audit[(audit.term == term) & (audit.kind == "for")]
        if len(a) == 0:
            reads[term] = "no deciding contacts"
            continue
        r = a.iloc[0]
        bits = [f"median surface distance {r['median_d']:.2f} A",
                f"median burial {r['median_burial']:.0f} receptor atoms"]
        if term == "hbond" and not pd.isna(r.get("median_angle", np.nan)):
            bits.append(f"median acceptor angle {r['median_angle']:.0f} deg")
            bits.append(f"**{r['frac_implausible']:.1%} geometrically "
                        f"impossible** (angle < {HBOND_ANGLE_MIN:.0f} deg)")
        if term == "hydrophobic" and not pd.isna(r.get("frac_solvent_exposed",
                                                       np.nan)):
            bits.append(f"**{r['frac_solvent_exposed']:.1%} on "
                        f"solvent-exposed ligand atoms**")
        reads[term] = "; ".join(bits)

    gap = {
        "repulsion": (
            f"Pauli exclusion is a prohibition; this is a price. "
            f"{veto['overlap_costing_one_hbond_A']:.2f} A of interpenetration "
            f"costs exactly one hydrogen bond, and "
            f"{veto['n_that_also_clash_worse']} of "
            f"{veto['n_decoys_beating_native']} decoys that beat the native "
            f"clash worse than it does."),
        "hbond": ("No angular dependence. The term fires on heavy-atom "
                  "distance alone, so a donor-acceptor pair at an impossible "
                  "geometry earns full credit."),
        "hydrophobic": ("A pairwise C-C distance sum, but the hydrophobic "
                        "effect scales with buried area. The term cannot see "
                        "solvent, so it rewards exposed contacts."),
        "gauss1": ("Isotropic and type-independent: one curve for every pair "
                   "of elements, with no dependence on polarisability."),
        "gauss2": ("No physical claim to audit against. Its minimum sits well "
                   "outside atomic contact."),
    }

    lines = ["# How the scoring function actually decides", "",
             "Part A (what each term reads) joined to Part B (the order the "
             "terms are consulted in), on the "
             f"{tag} decoy pool.", "",
             "## The order, derived from the data", "",
             "`settles_from_pctile` is the lowest percentile of "
             "*decoy-is-worse-on-this-term* at which the term alone already "
             "decides every comparison correctly. A gate settles the question "
             "at the median; a term that only matters in its own tail settles "
             "it late, or never (999).", ""]
    lines.append(_md_table(O))
    lines += ["", "## Level by level", ""]

    for rank, row in enumerate(O.itertuples(), 1):
        t = row.term
        settles = ("settles every comparison from the "
                   f"{row.settles_from_pctile}th percentile up"
                   if row.settles_from_pctile < 999 else
                   "never settles the question on its own")
        lines += [
            f"### {rank}. {t}", "",
            f"- **Position:** {settles}; correct on "
            f"{row.decided_at_median:.1%} of comparisons where the decoy is "
            f"merely worse than the median on this term; root split of the "
            f"learned tree in {row.root_split_frac:.0%} of bootstraps.",
            f"- **Decisive:** {row.decisive_for} pairs saved, "
            f"{row.decisive_against} pairs broken.",
            f"- **What it is reading:** {reads[t]}.",
            f"- **Where that departs from the physics:** {gap[t]}", ""]

    (OUT / "synthesis.md").write_text("\n".join(lines))
    say("\n=== Synthesis ===")
    say(O.to_string(index=False))
    say(f"  wrote {OUT / 'synthesis.md'}")
    return O


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "A", "B", "pool"])
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--force-pool", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--uniform", action="store_true",
                    help="use uniform random starts in the autobox instead of "
                         "perturbations of the crystal pose")
    ap.add_argument("--starts", type=int, default=UNIFORM_STARTS)
    ap.add_argument("--scale", type=int, default=1,
                    help="multiply decoys per complex (1 = the 50 of "
                         "BINS_RELAX). Only grows the count; the RMSD "
                         "distribution of the decoy set is unchanged.")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    say("loading templates and receptor typing")
    with open(DATA / "templates.pkl", "rb") as fh:
        templates = pickle.load(fh)
    residue_types = template.build_residue_types(template.collect_resnames())
    codes = sorted(templates)
    if args.limit:
        codes = codes[:args.limit]
    templates = {c: templates[c] for c in codes}
    folds = scoring.make_folds(codes, n_folds=N_FOLDS, seed=SEED)
    w = scoring.weight_vector(scoring.VINA_WEIGHTS)
    say(f"  {len(codes)} complexes, {N_FOLDS} folds {[len(f) for f in folds]}")

    if args.uniform:
        cp = uniform_pool(templates, residue_types, codes,
                          force=args.force_pool, n_jobs=args.jobs,
                          n_starts=args.starts)
        say(f"  uniform pool: {sum(len(v) for v in cp.values())} poses")
    else:
        cp = coord_pool(templates, residue_types, codes, force=args.force_pool,
                        n_jobs=args.jobs, scale=args.scale)
    if args.scale != 1:
        # The reproducibility check only applies to the scale-1 pool, which is
        # the one the cached results were built on.
        say(f"  decoy scale x{args.scale}: "
            f"{sum(len(v) for v in cp.values())} poses")
    if args.stage == "pool":
        return

    if args.stage in ("all", "A"):
        part_a(cp, templates, residue_types, codes, w)
    if args.stage in ("all", "B") and args.uniform:
        # The uniform pool is its own reported decoy set, so it gets its own
        # suffixed outputs rather than overwriting the minimised ones.
        part_b(cp, codes, folds, tag="uniform")
        say(f"\ndone in {(time.time() - t0)/60:.1f} min -> {OUT}")
        return

    if args.stage in ("all", "B"):
        L, DD, V, R, dF, owner, oof = part_b(cp, codes, folds)
        figure_boundary(dF, owner, oof)

        # The minimised pool is nearly saturated (>99% pairwise), so there is
        # no headroom for any rule to show itself.  Re-run the whole ladder on
        # the self-consistent pool, where the function actually struggles.
        sc = sorted(CACHE.glob("selfcons-*.pkl"))
        if sc:
            with open(sc[0], "rb") as fh:
                _, _, sc_pool = pickle.load(fh)
            sc_pool = sc_pool[sc_pool["code"].isin(codes)]
            part_b(cp, codes, folds, df=sc_pool, tag="selfconsistent")
            synthesis("selfconsistent")
        else:
            say("\n  (no self-consistent pool cached; skipping the hard pool)")
            synthesis("minimised")

    say(f"\ndone in {(time.time() - t0)/60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
