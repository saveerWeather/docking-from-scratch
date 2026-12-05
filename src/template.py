# src/template.py

from pathlib import Path

import numpy as np
import requests
import gemmi
import networkx as nx

import atomtypes
from pose import dihedral


HERE = Path(__file__).parent
DATA = HERE.parent / "data"
PREP = DATA / "PREP"
RECEPTOR = DATA / "RECEPTOR"
CCD = DATA / "CCD"
CCD.mkdir(exist_ok=True)


def load_ligand_codes():
    codes = {}
    text = (DATA / "ads_codes.txt").read_text()
    for chunk in text.split(","):
        parts = chunk.split()
        if len(parts) != 2:
            continue
        codes[parts[0]] = parts[1]
    return codes


LIG = load_ligand_codes()


def read_lig(code):
    serial = []
    name = []
    element = []
    xyz = []

    for line in (PREP / f"{code}_ligand.pdb").read_text().splitlines():
        if not line.startswith("HETATM"):
            continue
        el = line[76:78].strip().upper()
        if el == "H":
            continue
        serial.append(int(line[6:11]))
        name.append(line[12:16].strip())
        element.append(el)
        xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])

    return {
        "serial": serial,
        "name": name,
        "element": element,
        "X0": np.array(xyz),
    }


def read_conect(code, keep):
    bonds = {}
    for s in keep:
        bonds[s] = set()

    for line in (PREP / f"{code}_ligand.pdb").read_text().splitlines():
        if not line.startswith("CONECT"):
            continue

        numbers = []
        for field in line.split()[1:]:
            numbers.append(int(field))

        owner = numbers[0]
        partners = numbers[1:]

        if owner not in bonds:
            continue
        for partner in partners:
            if partner not in bonds:
                continue
            bonds[owner].add(partner)
            bonds[partner].add(owner)

    return bonds


def fetch_ccd(lig_code):
    path = CCD / f"{lig_code}.cif"
    if path.exists():
        return path

    url = f"https://files.rcsb.org/ligands/download/{lig_code}.cif"
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    text = response.text
    if not text.startswith("data_"):
        raise ValueError(f"{lig_code}: response is not a cif")

    path.write_text(text)
    return path


def parse_ccd(path):
    block = gemmi.cif.read(str(path)).sole_block()

    ccd_atoms = {}
    for row in block.find("_chem_comp_atom.", ["atom_id", "type_symbol"]):
        name = gemmi.cif.as_string(row[0])
        el = gemmi.cif.as_string(row[1]).upper()
        ccd_atoms[name] = {"element": el}

    ccd_bonds = {}
    for row in block.find("_chem_comp_bond.",
                          ["atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"]):
        name_a = gemmi.cif.as_string(row[0])
        name_b = gemmi.cif.as_string(row[1])
        order = gemmi.cif.as_string(row[2])
        aromatic = gemmi.cif.as_string(row[3]) == "Y"
        ccd_bonds[frozenset({name_a, name_b})] = {"order": order, "aromatic": aromatic}

    return ccd_atoms, ccd_bonds


def intra_pair_mask(names, bonds, rotatable):
    """Which ligand atom pairs contribute to c_intra.

    Vina's score is c = c_inter + c_intra, where the intramolecular sum runs
    over "pairs of atoms that can move relative to each other, normally
    excluding 1-4 interactions, i.e. atoms separated by 3 consecutive covalent
    bonds". So a pair is eligible when both hold:

      - the atoms sit in DIFFERENT rigid fragments. Within one fragment the
        interatomic distance is fixed for every pose, so the pair contributes
        the same constant to every score and cannot affect ranking.
      - their graph distance on the full bond graph is > 3. Closer than that
        and the geometry is set by bonded terms, not by the scoring function.

    Returned mask is STRICTLY UPPER TRIANGULAR: each pair appears once, at
    [i, j] with i < j. This differs from the inter case, where every [i, j] is
    already a distinct ligand/receptor pair. A consumer must not symmetrise it
    or double-count.

    Computed once per ligand at template build time, because it sits in the
    search's inner loop.
    """
    n = len(names)

    G = nx.Graph()
    for name in names:
        G.add_node(name)
    for pair in bonds:
        a, b = tuple(pair)
        G.add_edge(a, b)

    # Rigid fragments: the bond graph with every rotatable bond cut.
    F = G.copy()
    for pair in rotatable:
        a, b = tuple(pair)
        F.remove_edge(a, b)

    fragment_of = {}
    for index, component in enumerate(nx.connected_components(F)):
        for name in component:
            fragment_of[name] = index

    path_length = dict(nx.all_pairs_shortest_path_length(G))

    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            name_i = names[i]
            name_j = names[j]
            if fragment_of[name_i] == fragment_of[name_j]:
                continue
            if path_length[name_i].get(name_j, 99) <= 3:
                continue
            mask[i, j] = True

    return mask


def build_template(code):
    lig_code = LIG[code]

    lig = read_lig(code)
    assert len(set(lig["name"])) == len(lig["name"]), f"{code}: duplicate atom names"

    serial_to_name = {}
    for i in range(len(lig["serial"])):
        serial_to_name[lig["serial"][i]] = lig["name"][i]

    name_to_row = {}
    for i in range(len(lig["name"])):
        name_to_row[lig["name"][i]] = i

    raw_bonds = read_conect(code, set(lig["serial"]))

    pdb_bonds = set()
    for a in raw_bonds:
        for b in raw_bonds[a]:
            pdb_bonds.add(frozenset({serial_to_name[a], serial_to_name[b]}))

    ccd_atoms, ccd_bonds = parse_ccd(fetch_ccd(lig_code))

    ccd_heavy_atoms = set()
    for name in ccd_atoms:
        if ccd_atoms[name]["element"] != "H":
            ccd_heavy_atoms.add(name)

    ccd_heavy_bonds = set()
    for pair in ccd_bonds:
        name_a, name_b = tuple(pair)
        if name_a in ccd_heavy_atoms and name_b in ccd_heavy_atoms:
            ccd_heavy_bonds.add(pair)

    warnings = []
    extra_atoms = set(lig["name"]) - set(ccd_atoms)
    if extra_atoms:
        warnings.append(f"atoms not in CCD: {sorted(extra_atoms)}")
    unmodelled = ccd_heavy_atoms - set(lig["name"])
    if unmodelled:
        warnings.append(f"{len(unmodelled)} heavy atoms unmodelled")
    if pdb_bonds - ccd_heavy_bonds:
        warnings.append(f"bonds not in CCD: {sorted(pdb_bonds - ccd_heavy_bonds)}")
    if ccd_heavy_bonds - pdb_bonds:
        warnings.append(f"CCD bonds missing from CONECT: {sorted(ccd_heavy_bonds - pdb_bonds)}")

    bond_orders = {}
    for pair in pdb_bonds:
        if pair in ccd_bonds:
            bond_orders[pair] = ccd_bonds[pair]

    # X-Score atom typing. Uses the full CCD graph, hydrogens included: donor
    # status is "does this O or N carry an H", which the PDB graph cannot answer.
    types, radii = atomtypes.type_molecule(lig["name"], ccd_atoms, ccd_bonds)
    assert len(types) == len(lig["name"])

    # Adjacency over the FULL CCD graph, hydrogens included. The PDB graph has
    # no hydrogens, so it cannot answer "does this nitrogen carry an H" -- which
    # is what separates a planar secondary amide from a rotatable tertiary one.
    ccd_adj = {}
    for name in ccd_atoms:
        ccd_adj[name] = set()
    for pair in ccd_bonds:
        name_a, name_b = tuple(pair)
        if name_a in ccd_adj and name_b in ccd_adj:
            ccd_adj[name_a].add(name_b)
            ccd_adj[name_b].add(name_a)

    def element_of(name):
        if name not in ccd_atoms:
            return None
        return ccd_atoms[name]["element"]

    def is_frozen_amide(pair):
        """True for a secondary amide or thioamide C-N bond.

        Frozen when the carbon is double-bonded to O or S and the nitrogen
        carries at least one hydrogen. Tertiary amides (no H on N) stay
        rotatable, matching Meeko / Vina ligand prep.
        """
        name_a, name_b = tuple(pair)
        for c_name, n_name in ((name_a, name_b), (name_b, name_a)):
            if element_of(c_name) != "C" or element_of(n_name) != "N":
                continue
            if not any(element_of(nb) == "H" for nb in ccd_adj.get(n_name, ())):
                continue
            for nb in ccd_adj.get(c_name, ()):
                if nb == n_name or element_of(nb) not in ("O", "S"):
                    continue
                bond = ccd_bonds.get(frozenset({c_name, nb}))
                if bond is not None and bond["order"] == "DOUB":
                    return True
        return False

    G = nx.Graph()
    for name in lig["name"]:
        G.add_node(name)
    for pair in pdb_bonds:
        a, b = tuple(pair)
        G.add_edge(a, b)

    if not nx.is_connected(G):
        warnings.append("ligand graph is disconnected")

    bridges = set()
    for a, b in nx.bridges(G):
        bridges.add(frozenset({a, b}))

    rotatable = []
    n_amides_frozen = 0
    for pair in sorted(bridges, key=sorted):
        if pair not in bond_orders:
            continue
        if bond_orders[pair]["order"] != "SING":
            continue
        a, b = tuple(pair)
        H = G.copy()
        H.remove_edge(a, b)
        parts = list(nx.connected_components(H))
        if len(parts[0]) < 2 or len(parts[1]) < 2:
            continue
        if is_frozen_amide(pair):
            n_amides_frozen += 1
            continue
        rotatable.append(pair)

    F = G.copy()
    for pair in rotatable:
        a, b = tuple(pair)
        F.remove_edge(a, b)
    fragments = []
    for component in nx.connected_components(F):
        fragments.append(set(component))

    root_fragment = max(fragments, key=len)
    root_atom = sorted(root_fragment)[0]

    X0 = lig["X0"]
    moving = {}
    torsion_atoms = {}
    tau0 = {}

    for pair in rotatable:
        a, b = tuple(pair)
        H = G.copy()
        H.remove_edge(a, b)
        for component in nx.connected_components(H):
            if root_atom not in component:
                moving[pair] = set(component)

        if a in moving[pair]:
            distal = a
            proximal = b
        else:
            distal = b
            proximal = a

        ref_prox = sorted(n for n in G[proximal] if n != distal)[0]
        ref_dist = sorted(n for n in G[distal] if n != proximal)[0]

        quad = (ref_prox, proximal, distal, ref_dist)
        torsion_atoms[pair] = quad
        tau0[pair] = dihedral(X0[name_to_row[quad[0]]],
                              X0[name_to_row[quad[1]]],
                              X0[name_to_row[quad[2]]],
                              X0[name_to_row[quad[3]]])

    return {
        "code": code,
        "lig_code": lig_code,
        "names": lig["name"],
        "elements": lig["element"],
        "X0": X0,
        "types": types,
        "radii": np.array(radii),
        "name_to_row": name_to_row,
        "bonds": pdb_bonds,
        "bond_orders": bond_orders,
        "rotatable": rotatable,
        "moving": moving,
        "torsion_atoms": torsion_atoms,
        "tau0": tau0,
        "root_atom": root_atom,
        "fragments": fragments,
        "n_fragments": len(fragments),
        "intra_mask": intra_pair_mask(lig["name"], pdb_bonds, rotatable),
        "n_amides_frozen": n_amides_frozen,
        "warnings": warnings,
    }

# --- receptor -----------------------------------------------------------------
#
# Same shape as the ligand side, different source of connectivity. The ligand
# gets its bonds from CONECT records; the receptor gets them per residue from
# that residue's CCD entry, looked up by residue name. Typing is the same
# function in both cases.
#
# Receptors are built on demand and never cached to disk. The one thing worth
# building once is the residue_types table: there are only ~25 distinct residue
# names across all 85 complexes, so the CCD fetches are cheap and heavily reused.


def read_receptor(code):
    """Parse data/RECEPTOR/{code}_receptor.pdb. Hydrogens are skipped."""
    resname = []
    chain = []
    resseq = []
    name = []
    element = []
    xyz = []

    for line in (RECEPTOR / f"{code}_receptor.pdb").read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        el = line[76:78].strip().upper()
        if el == "H":
            continue
        resname.append(line[17:20].strip())
        chain.append(line[21])
        # insertion code included: 52 and 52A are different residues
        resseq.append(line[22:27].strip())
        name.append(line[12:16].strip())
        element.append(el)
        xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])

    return {
        "resname": resname,
        "chain": chain,
        "resseq": resseq,
        "name": name,
        "element": element,
        "X": np.array(xyz),
    }


def collect_resnames():
    """Every distinct residue name across all 85 receptors, sorted."""
    resnames = set()
    for code in sorted(LIG):
        resnames.update(read_receptor(code)["resname"])
    return sorted(resnames)


# Residues whose CCD entry is not the form the residue takes in a protein at
# pH 7.4. The CCD gives the free amino acid, so histidine arrives doubly
# protonated -- the cation -- with an H on both ring nitrogens. The neutral
# form carries one, and which one depends on the local environment, which
# this code has no way to determine. Calling both donor_acceptor says "either
# nitrogen may donate or accept", which is the honest reading of an unknown
# tautomer and what most H-free scoring implementations do.
TAUTOMER_UNCERTAIN = {("HIS", "ND1"): "donor_acceptor",
                      ("HIS", "NE2"): "donor_acceptor"}

BACKBONE_N = "N"


def build_residue_types(resnames):
    """(resname, atom_name) -> (category, radius), from each residue's CCD.

    Built once and reused across every complex. Modified residues (CME, CSO,
    CSD) and single-atom groups (ZN, MG) need no special case: they have their
    own CCD entries, and a metal simply has no neighbours.

    Two corrections are applied, because the CCD describes the FREE amino
    acid and these atoms are not free in a polypeptide:

    * The backbone nitrogen is acylated by the peptide bond, so it carries one
      fewer hydrogen than the CCD shows. For most residues that is 2 -> 1 and
      the category is unchanged, still a donor. For proline it is 1 -> 0: a
      ring nitrogen with three heavy neighbours and no hydrogen at all, which
      cannot donate. Reading the CCD literally made every proline in every
      receptor a hydrogen-bond donor.

    * Carboxylates are deprotonated; see `atomtypes.is_oxyanion_oxygen`.

    Both are corrections to the INPUT of X-Score's rules, not to the rules.
    """
    residue_types = {}

    for resn in sorted(resnames):
        ccd_atoms, ccd_bonds = parse_ccd(fetch_ccd(resn))
        neighbours = atomtypes.build_neighbours(ccd_atoms, ccd_bonds)
        is_amino_acid = BACKBONE_N in ccd_atoms and "CA" in ccd_atoms

        for atom_name in ccd_atoms:
            if ccd_atoms[atom_name]["element"] == "H":
                continue

            override = None
            if is_amino_acid and atom_name == BACKBONE_N:
                n_h = sum(1 for x in neighbours[atom_name]
                          if ccd_atoms[x]["element"] == "H")
                override = max(0, n_h - 1)

            category = atomtypes.classify(atom_name, ccd_atoms, ccd_bonds,
                                          neighbours,
                                          n_hydrogens_override=override)
            category = TAUTOMER_UNCERTAIN.get((resn, atom_name), category)
            radius = atomtypes.radius(ccd_atoms[atom_name]["element"])
            residue_types[(resn, atom_name)] = (category, radius)

    return residue_types


def build_receptor(code, residue_types):
    """Apply the residue_types table to one receptor.

    Returns the four fields the scorer needs -- names, elements, X, types,
    radii -- plus resname/chain/resseq for debugging and a misses list of any
    (resname, atom_name) absent from the table.

    An atom that misses is dropped, so every returned array has the same length
    and "radii" stays a float array. The exploration notebook instead kept such
    atoms with category and radius set to None, which keeps the rows aligned
    with the input file but forces "radii" to dtype=object -- and an object
    array of floats silently kills vectorised arithmetic in the scorer, which
    is the one place this gets used. Misses are currently zero across all 85,
    so the two behave identically today; callers should still treat a non-empty
    "misses" as an error rather than ignore it.
    """
    rec = read_receptor(code)

    keep = []
    types = []
    radii = []
    misses = []

    for i in range(len(rec["name"])):
        key = (rec["resname"][i], rec["name"][i])
        if key not in residue_types:
            misses.append(key)
            continue
        category, radius = residue_types[key]
        keep.append(i)
        types.append(category)
        radii.append(radius)

    out = {
        "code": code,
        "names": [rec["name"][i] for i in keep],
        "elements": [rec["element"][i] for i in keep],
        "X": rec["X"][keep],
        "types": types,
        "radii": np.array(radii),
        "resname": [rec["resname"][i] for i in keep],
        "chain": [rec["chain"][i] for i in keep],
        "resseq": [rec["resseq"][i] for i in keep],
        "misses": misses,
    }
    _demote_metal_ligated_nitrogens(out)
    return out


METAL_COORDINATION_CUTOFF = 2.5
RING_NITROGENS = {("HIS", "ND1"), ("HIS", "NE2")}


def _demote_metal_ligated_nitrogens(rec):
    """A histidine nitrogen bonded to a metal cannot donate a hydrogen bond.

    `build_residue_types` calls both histidine ring nitrogens donor_acceptor,
    because the CCD gives the doubly protonated cation and the neutral
    tautomer is unknowable from the residue alone. One case IS knowable: a
    ring nitrogen coordinating a metal has spent its lone pair on the metal
    and carries no proton, so it accepts and never donates. Ignoring this made
    every zinc-site histidine a donor, which is where the hydrogen-bond term
    disagreed most with real Vina -- the catalytic histidines of a
    metalloprotease all sit inside the pocket, so the error landed precisely
    on the atoms that matter.

    Needs coordinates, which is why it lives here and not in the per-residue
    table. Mutates `types` in place.
    """
    metals = np.array([rec["X"][i] for i in range(len(rec["X"]))
                       if rec["elements"][i] in atomtypes.METALS])
    if len(metals) == 0:
        return
    for i in range(len(rec["X"])):
        if (rec["resname"][i], rec["names"][i]) not in RING_NITROGENS:
            continue
        if rec["types"][i] != "donor_acceptor":
            continue
        gap = np.linalg.norm(metals - rec["X"][i], axis=1).min()
        if gap < METAL_COORDINATION_CUTOFF:
            rec["types"][i] = "acceptor"
