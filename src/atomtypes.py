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


def classify(name, ccd_atoms, ccd_bonds, neighbours):
    element, n_hydrogens, neighbour_elements, has_multiple_bond = atom_facts(
        name, ccd_atoms, ccd_bonds, neighbours)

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