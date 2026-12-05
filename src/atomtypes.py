# src/atomtypes.py

RADII = {
    "C": 1.9,
    "N": 1.8,
    "O": 1.7,
    "S": 2.0,
    "P": 2.1,
    "F": 1.5,
    "CL": 1.8,
    "BR": 2.0,
    "I": 2.2,
}

METAL_RADIUS = 1.2

METALS = {"MG", "ZN", "MN", "CA", "FE", "NI", "CO", "CU", "CD", "HG", "K", "NA","V"}
HALOGENS = {"F", "CL", "BR", "I"}
HETEROATOMS = {"N", "O", "S", "P"}

CATEGORIES = ("donor", "acceptor", "donor_acceptor", "polar", "hydrophobic")


def build_neighbours(ccd_atoms, ccd_bonds):
    neighbours = {}
    for name in ccd_atoms:
        neighbours[name] = []
    for pair in ccd_bonds:
        a, b = tuple(pair)
        neighbours[a].append(b)
        neighbours[b].append(a)
    return neighbours


def atom_facts(name, ccd_atoms, ccd_bonds, neighbours):
    element = ccd_atoms[name]["element"]

    n_hydrogens = 0
    neighbour_elements = set()
    has_multiple_bond = False

    for other in neighbours[name]:
        other_element = ccd_atoms[other]["element"]
        neighbour_elements.add(other_element)

        if other_element == "H":
            n_hydrogens += 1

        order = ccd_bonds[frozenset({name, other})]["order"]
        if order in ("DOUB", "TRIP"):
            has_multiple_bond = True

    return element, n_hydrogens, neighbour_elements, has_multiple_bond


def is_oxyanion_oxygen(name, ccd_atoms, neighbours):
    """True for an oxygen in a carboxylate, phosphate or sulfate group.

    The CCD describes a free, neutral molecule, so it carries the acidic
    proton: GLU gets HE2 on OE2, ASP gets HD2 on OD2, every residue gets HXT
    on OXT. At pH 7.4 those groups are ionised and neither oxygen donates.
    Reading the CCD hydrogen literally types them `donor_acceptor`, which is
    the single biggest typing error in this code's history.

    Detected from the graph rather than from a residue-name table, so the
    same correction applies to ligands, which carry carboxylates too.

    An ester or an acid ester escapes the rule, because its second oxygen has
    two heavy neighbours rather than one.
    """
    heavy = [x for x in neighbours[name] if ccd_atoms[x]["element"] != "H"]
    if len(heavy) != 1:
        return False
    centre = heavy[0]
    if ccd_atoms[centre]["element"] not in ("C", "P", "S"):
        return False
    terminal_o = 0
    for other in neighbours[centre]:
        if ccd_atoms[other]["element"] != "O":
            continue
        o_heavy = [x for x in neighbours[other]
                   if ccd_atoms[x]["element"] != "H"]
        if len(o_heavy) == 1:
            terminal_o += 1
    return terminal_o >= 2


def is_amidinium_nitrogen(name, ccd_atoms, neighbours):
    """True for a nitrogen in a guanidinium or amidinium group.

    Arginine's side chain is the important case. The CCD draws one C=N double
    bond, so the plain sp2 rule ("a nitrogen with a multiple bond has a lone
    pair to donate into") marks that nitrogen an acceptor. It is not one: at
    pH 7.4 the guanidinium carries +1, the charge is delocalised over all
    three nitrogens, every one of them is protonated, and none has a lone pair
    free. Arginine donates and never accepts.

    Graph-detected, so ligand amidines and guanidines -- the warhead of most
    serine-protease inhibitors -- get the same treatment.
    """
    if ccd_atoms[name]["element"] != "N":
        return False
    # The nitrogen must be TERMINAL -- its only heavy neighbour is the central
    # carbon. Without this, the rule also fires on the ring nitrogens of any
    # diazine, because in a 2-aminopyrimidine C2 likewise carries two or three
    # nitrogens. Those ring nitrogens are the hinge-binding ACCEPTORS of most
    # kinase inhibitors, so stripping them would be far worse than the
    # arginine error this rule exists to fix.
    heavy = [x for x in neighbours[name] if ccd_atoms[x]["element"] != "H"]
    if len(heavy) != 1:
        return False
    for other in neighbours[name]:
        if ccd_atoms[other]["element"] != "C":
            continue
        n_nitrogens = sum(1 for x in neighbours[other]
                          if ccd_atoms[x]["element"] == "N")
        if n_nitrogens >= 2:
            return True
    return False


def classify(name, ccd_atoms, ccd_bonds, neighbours, n_hydrogens_override=None):
    """X-Score's five categories, from the paper's rules.

    `n_hydrogens_override` exists because the hydrogen count the CCD reports
    is the one the free molecule has, which is not always the one the atom
    has in context -- see `build_residue_types` for the peptide bond.
    """
    element, n_hydrogens, neighbour_elements, has_multiple_bond = atom_facts(
        name, ccd_atoms, ccd_bonds, neighbours)
    if n_hydrogens_override is not None:
        n_hydrogens = n_hydrogens_override
    if element == "O" and is_oxyanion_oxygen(name, ccd_atoms, neighbours):
        n_hydrogens = 0

    if element in METALS:
        return "donor"

    if element in HALOGENS:
        return "hydrophobic"

    if element in ("S", "P"):
        return "polar"

    if element == "C":
        if neighbour_elements & HETEROATOMS:
            return "polar"
        return "hydrophobic"

    if element in ("O", "N"):
        is_donor = n_hydrogens > 0

        if element == "O":
            is_acceptor = True
        elif is_amidinium_nitrogen(name, ccd_atoms, neighbours):
            is_acceptor = False
        else:
            is_acceptor = has_multiple_bond

        if is_donor and is_acceptor:
            return "donor_acceptor"
        if is_donor:
            return "donor"
        if is_acceptor:
            return "acceptor"
        return "polar"

    raise ValueError(f"unhandled element {element} on atom {name}")


def radius(element):
    if element in METALS:
        return METAL_RADIUS
    if element in RADII:
        return RADII[element]
    raise ValueError(f"no radius for element {element}")


def is_hydrophobic(category):
    return category == "hydrophobic"


def is_donor(category):
    return category in ("donor", "donor_acceptor")


def is_acceptor(category):
    return category in ("acceptor", "donor_acceptor")


def type_molecule(names, ccd_atoms, ccd_bonds):
    neighbours = build_neighbours(ccd_atoms, ccd_bonds)

    categories = []
    radii = []
    for name in names:
        categories.append(classify(name, ccd_atoms, ccd_bonds, neighbours))
        radii.append(radius(ccd_atoms[name]["element"]))

    return categories, radii